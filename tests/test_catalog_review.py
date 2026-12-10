"""Catalog, rounds, feedback and the review server, on a throwaway catalog (no Blender)."""

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import pytest

from foundry import cli, profile as prof, rounds
from foundry.catalog import Catalog, CatalogError, letters, read, write
from foundry.profile import Profile
from foundry.review.server import DEFAULT_PORT, serve


def recipe(name, brief="", parents=()):
    return {"family": "weapon", "name": name, "brief": brief,
            "parts": [{"id": "b", "part": "block"}], "lineage": {"parents": list(parents), "answers": []}}


def fake_build(cat, name, vid, ok=True):
    d = cat.variant_dir(name, vid)
    write(d / "report.json", {"ok": ok, "stats": {"tris": 12, "size": [0.5, 0.5, 0.5]},
                              "rules": [{"rule": "tri_budget", "ok": ok}]})
    (d / "sheet.png").write_bytes(b"\x89PNG fake")


@pytest.fixture
def cat(tmp_path):
    c = Catalog(tmp_path / "catalog")
    c.create("swords", "weapon", "heavy swords")
    return c


def ready_round(cat, n_variants=3):
    data = cat.new_round("swords", "first takes", [recipe(f"v{i}", f"take {i}") for i in range(n_variants)])
    for vid in data["variants"]:
        fake_build(cat, "swords", vid)
    cat.submit("swords", data["n"])
    return data


def test_letters_run_past_z():
    assert [letters(i) for i in (0, 25, 26, 27)] == ["A", "Z", "AA", "AB"]


def test_a_round_gets_lettered_variants_with_lineage(cat):
    data = cat.new_round("swords", "b", [recipe("a", "wide", ["r0-A"]), recipe("b")])
    assert data["variants"] == ["r1-A", "r1-B"] and data["status"] == "building"
    assert read(cat.variant_dir("swords", "r1-A") / "lineage.json")["parents"] == ["r0-A"]
    assert "lineage" not in read(cat.variant_dir("swords", "r1-A") / "recipe.json")


def test_submit_refuses_a_failing_or_unbuilt_variant(cat):
    cat.new_round("swords", "b", [recipe("a"), recipe("b"), recipe("c")])
    fake_build(cat, "swords", "r1-A")
    fake_build(cat, "swords", "r1-B", ok=False)
    with pytest.raises(CatalogError) as e:
        cat.submit("swords", 1)
    assert "r1-B: failed (tri_budget)" in str(e.value) and "r1-C: not built" in str(e.value)


def test_next_round_waits_for_the_review(cat):
    ready_round(cat)
    with pytest.raises(CatalogError, match="not reviewed"):
        cat.new_round("swords", "again", [recipe("x")])
    cat.mark_reviewed("swords", 1)
    assert cat.new_round("swords", "again", [recipe("x")])["variants"] == ["r2-A"]


def test_drop_only_before_submission(cat):
    cat.new_round("swords", "b", [recipe("a"), recipe("b")])
    assert cat.drop("swords", "r1-B")["variants"] == ["r1-A"]
    fake_build(cat, "swords", "r1-A")
    cat.submit("swords", 1)
    with pytest.raises(CatalogError):
        cat.drop("swords", "r1-A")


def test_verdicts_are_kept_per_reviewer(cat):
    ready_round(cat)
    cat.set_verdict("swords", "r1-A", "ana", "like", "the weight")
    cat.set_verdict("swords", "r1-A", "sam", "cut", "too plain")
    v = read(cat.variant_dir("swords", "r1-A") / "verdicts.json")
    assert v["ana"]["verdict"] == "like" and v["sam"]["verdict"] == "cut"
    with pytest.raises(CatalogError):
        cat.set_verdict("swords", "r1-A", "ana", "love")


def test_feedback_groups_by_the_strongest_verdict(cat):
    ready_round(cat, 4)
    write(cat.variant_dir("swords", "r1-A") / "parts.json", sword_parts())
    tip_r = next(p for p in sword_parts()["parts"] if p["id"] == "guard")["anchors"]["tip_r"]["origin"]
    cat.set_verdict("swords", "r1-A", "ana", "like", "blade weight", [{"kind": "pin", "n": 1, "part": "guard", "point": gl(tip_r), "note": "curl"}])
    cat.set_verdict("swords", "r1-A", "sam", "cut", "")
    cat.set_verdict("swords", "r1-B", "ana", "cut", "too thin")
    cat.set_verdict("swords", "r1-C", "ana", "use", "this one")
    cat.set_round_note("swords", 1, "ana", "all a bit thin")
    cat.mark_reviewed("swords", 1)
    fb = rounds.feedback(cat, "swords")
    assert [e["id"] for e in fb["like"]] == ["r1-A"]
    assert [e["id"] for e in fb["cut"]] == ["r1-B"]
    assert [e["id"] for e in fb["use"]] == ["r1-C"]
    assert [e["id"] for e in fb["none"]] == ["r1-D"]
    text = rounds.feedback_text(fb)
    assert "round note (ana): all a bit thin" in text
    assert 'ana: "blade weight"' in text and 'mark 1 (pin, guard: along_span 1.00' in text and '"curl"' in text


def test_feedback_needs_a_reviewed_round(cat):
    ready_round(cat)
    with pytest.raises(CatalogError, match="no reviewed round"):
        rounds.feedback(cat, "swords")


def test_bad_names_are_refused(cat):
    with pytest.raises(CatalogError):
        cat.create("../escape", "weapon", "x")


# --- the server ------------------------------------------------------------

@pytest.fixture
def server(cat):
    ready_round(cat)
    srv = serve(cat, Profile(root=cat.root), 0, "ana")
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_server_lists_and_serves(server):
    cols = json.loads(get(server + "/api/collections")[1])
    assert cols[0]["name"] == "swords" and cols[0]["waiting"] == 1
    view = json.loads(get(server + "/api/collection/swords")[1])
    assert [v["id"] for v in view["rounds"][0]["variants"]] == ["r1-A", "r1-B", "r1-C"]
    assert get(server + "/files/swords/round-1/r1-A/sheet.png")[1].startswith(b"\x89PNG")
    assert b"Foundry review" in get(server + "/")[1]
    assert get(server + "/static/vendor/three.module.min.js")[0] == 200


def test_server_refuses_paths_outside_the_catalog(server):
    for bad in ("/files/../../etc/passwd.json", "/files/swords/round-1/r1-A/recipe.py", "/static/../server.py"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(server + bad)
        assert e.value.code in (403, 404)


def test_server_saves_verdicts_notes_and_the_review(server, cat):
    post(server + "/api/verdict", {"collection": "swords", "variant": "r1-B", "by": "ana", "verdict": "like", "comment": "nice"})
    post(server + "/api/round-note", {"collection": "swords", "round": 1, "by": "ana", "note": "wider"})
    out = post(server + "/api/reviewed", {"collection": "swords", "round": 1})
    assert out["status"] == "reviewed"
    assert read(cat.variant_dir("swords", "r1-B") / "verdicts.json")["ana"]["comment"] == "nice"
    assert cat.round("swords", 1)["notes"]["ana"] == "wider"


def test_server_reports_bad_input(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(server + "/api/verdict", {"collection": "swords", "variant": "r1-A", "verdict": "love"})
    assert e.value.code == 400


# --- marks -------------------------------------------------------------------

from foundry import marks as mk, recipe as rec  # noqa: E402

SWORD = json.loads((__import__("pathlib").Path(__file__).parent.parent / "examples" / "weapon" / "greatsword.json").read_text(encoding="utf-8"))


def gl(p):
    """foundry (x, y fwd, z up) -> glTF (x, y up, z back), as the page sends points."""
    return [p[0], p[2], -p[1]]


def sword_parts():
    return rec.assemble(SWORD).parts_json()


def test_a_pin_at_the_tip_is_the_end_of_the_blade():
    pj = sword_parts()
    tip = next(p for p in pj["parts"] if p["id"] == "blade")["anchors"]["tip"]["origin"]
    m = mk.resolve({"kind": "pin", "n": 1, "part": "blade", "point": gl(tip), "note": "x"}, pj)
    assert m["at"]["to_tip"] == pytest.approx(1.0, abs=1e-3)
    assert m["at"]["across"] == pytest.approx(0.5, abs=1e-3)  # on the centre line


def test_an_arrow_up_the_blade_is_a_length_change_in_metres():
    pj = sword_parts()
    tip = next(p for p in pj["parts"] if p["id"] == "blade")["anchors"]["tip"]["origin"]
    end = [tip[0] + 0.01, tip[1], tip[2] + 0.23]
    m = mk.resolve({"kind": "drag", "n": 2, "part": "blade", "from": gl(tip), "to": gl(end)}, pj)
    assert m["axis"] == "to_tip" and m["param"] == "length"
    assert m["metres"] == pytest.approx(0.23, abs=1e-3)
    assert m["to_at"]["to_tip"] == pytest.approx(1 + 0.23 / 1.9, abs=1e-3)


def test_an_arrow_across_the_guard_reads_as_span():
    pj = sword_parts()
    g = next(p for p in pj["parts"] if p["id"] == "guard")
    right = g["anchors"]["tip_r"]["origin"]
    out = [right[0] + 0.1, right[1], right[2]]
    m = mk.resolve({"kind": "drag", "n": 1, "part": "guard", "from": gl(right), "to": gl(out)}, pj)
    assert m["axis"] == "along_span" and m["param"] == "span" and m["metres"] == pytest.approx(0.1, abs=1e-3)
    assert m["at"]["along_span"] == pytest.approx(1.0, abs=1e-2)


def test_a_lasso_keeps_only_real_parts():
    m = mk.resolve({"kind": "area", "n": 3, "parts": ["grip", "pommel", "nope"]}, sword_parts())
    assert m["parts"] == ["grip", "pommel"]


def test_marks_on_an_unknown_part_or_kind_are_refused():
    with pytest.raises(mk.MarkError):
        mk.resolve({"kind": "pin", "part": "hilt", "point": [0, 0, 0]}, sword_parts())
    with pytest.raises(mk.MarkError):
        mk.resolve({"kind": "circle"}, sword_parts())


def test_verdicts_store_resolved_marks_and_feedback_reads_them(cat):
    ready_round(cat, 1)
    write(cat.variant_dir("swords", "r1-A") / "parts.json", sword_parts())
    tip = next(p for p in sword_parts()["parts"] if p["id"] == "blade")["anchors"]["tip"]["origin"]
    cat.set_verdict("swords", "r1-A", "ana", "like", "", [
        {"kind": "drag", "n": 1, "part": "blade", "from": gl(tip), "to": gl([tip[0], tip[1], tip[2] + 0.2]), "note": "longer, to here"}])
    cat.mark_reviewed("swords", 1)
    text = rounds.feedback_text(rounds.feedback(cat, "swords"))
    assert "arrow +0.200 m along to_tip (changes length)" in text and '"longer, to here"' in text


# --- new bug fixes & features (rounds, brief, export, cli, port) -------------

def test_round_note_rejects_empty_reviewer(cat, server):
    with pytest.raises(CatalogError, match="reviewer"):
        cat.set_round_note("swords", 1, "   ", "note")
    with pytest.raises(urllib.error.HTTPError) as e:
        post(server + "/api/round-note", {"collection": "swords", "round": 1, "by": "  ", "note": "x"})
    assert e.value.code == 400


def test_default_review_port_is_8766():
    assert DEFAULT_PORT == 8766


def test_cli_catches_errors_cleanly_without_tracebacks(tmp_path, capsys):
    assert cli.main(["check", str(tmp_path / "missing.json")]) == 1
    assert "FAIL" in capsys.readouterr().out

    assert cli.main(["build", str(tmp_path / "missing.json"), "--no-render"]) == 1
    assert "error:" in capsys.readouterr().out

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert cli.main(["build", str(bad_json), "--no-render"]) == 1
    assert "error:" in capsys.readouterr().out

    bad_prof = tmp_path / "bad.toml"
    bad_prof.write_text("[unknown]\nx = 1\n", encoding="utf-8")
    assert cli.main(["--profile", str(bad_prof), "status"]) == 1
    assert "error:" in capsys.readouterr().out

    assert cli.main(["parts", "nonexistent_part"]) == 1
    assert "error:" in capsys.readouterr().out


def test_round_new_checks_family_and_reports_all_bad_recipes_in_batch(tmp_path, capsys):
    prof_path = tmp_path / "profile.toml"
    prof_path.write_text('[foundry]\nroot = "."\ncatalog = "cat"\n[family.weapon]\ntri_budget = 500\n', encoding="utf-8")
    assert cli.main(["--profile", str(prof_path), "new", "swords", "--family", "weapon", "--ask", "swords"]) == 0
    capsys.readouterr()

    wrong_fam = tmp_path / "a.json"
    wrong_fam.write_text(json.dumps({"family": "prop", "name": "a", "parts": [{"id": "b", "part": "block"}]}), encoding="utf-8")
    bad_part = tmp_path / "b.json"
    bad_part.write_text(json.dumps({"family": "weapon", "name": "b", "parts": [{"id": "x", "part": "nope"}]}), encoding="utf-8")

    rc = cli.main(["--profile", str(prof_path), "round", "new", "swords", str(wrong_fam), str(bad_part), "--brief", "try", "--no-build"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "a.json" in out and "expected 'weapon'" in out
    assert "b.json" in out and "unknown part 'nope'" in out


def test_round_fix_validates_before_writing_and_bad_only_fails(tmp_path, capsys):
    prof_path = tmp_path / "profile.toml"
    prof_path.write_text('[foundry]\nroot = "."\ncatalog = "cat"\n[family.weapon]\ntri_budget = 500\n', encoding="utf-8")
    assert cli.main(["--profile", str(prof_path), "new", "swords", "--family", "weapon", "--ask", "swords"]) == 0
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"family": "weapon", "name": "g", "parts": [{"id": "b", "part": "block"}]}), encoding="utf-8")
    assert cli.main(["--profile", str(prof_path), "round", "new", "swords", str(good), "--brief", "r1", "--no-render"]) == 0
    capsys.readouterr()

    # round fix with bad recipe must fail and keep existing recipe.json intact
    cat = Catalog(tmp_path / "cat")
    before = read(cat.variant_dir("swords", "r1-A") / "recipe.json")
    bad_fix = tmp_path / "bad_fix.json"
    bad_fix.write_text(json.dumps({"family": "prop", "name": "bad", "parts": [{"id": "b", "part": "block"}]}), encoding="utf-8")
    assert cli.main(["--profile", str(prof_path), "round", "fix", "swords", "r1-A", str(bad_fix), "--no-render"]) == 1
    assert read(cat.variant_dir("swords", "r1-A") / "recipe.json") == before

    # round build --only <bad_id> must return 1 with a clear error
    capsys.readouterr()
    assert cli.main(["--profile", str(prof_path), "round", "build", "swords", "--only", "r1-Z", "--no-render"]) == 1
    assert "unknown variant" in capsys.readouterr().out


def test_brief_includes_style_bible_parts_and_round_feedback_with_parents(tmp_path, capsys):
    bible = tmp_path / "art-bible.md"
    bible.write_text("# Visual Rules\nAlways keep strong silhouettes.\n", encoding="utf-8")
    prof_path = tmp_path / "profile.toml"
    prof_path.write_text(
        '[foundry]\nroot = "."\ncatalog = "cat"\n'
        '[style]\nbible = ["art-bible.md", "missing.md"]\nrules = ["Bold primary forms."]\n'
        '[family.weapon]\ntri_budget = 500\nsockets = ["grip"]\nguidance = "Heavy blades."\nround_first = 6\nround_next = 3\n',
        encoding="utf-8",
    )
    assert cli.main(["--profile", str(prof_path), "new", "swords", "--family", "weapon", "--ask", "heavy swords"]) == 0
    capsys.readouterr()

    # Round 0 brief (no rounds yet)
    assert cli.main(["--profile", str(prof_path), "brief", "swords"]) == 0
    txt = capsys.readouterr().out
    assert "Bold primary forms." in txt
    assert "Always keep strong silhouettes." in txt
    assert "MISSING" in txt
    assert "Heavy blades." in txt
    assert "blade (" in txt and "round 1 (target: 6 variants)" in txt
    assert "foundry round new swords" in txt

    # Add a reviewed round with a liked variant + mark + cut variant
    cat = Catalog(tmp_path / "cat")
    cat.new_round("swords", "r1", [SWORD, recipe("cut_one")])
    for vid in ("r1-A", "r1-B"):
        fake_build(cat, "swords", vid)
    write(cat.variant_dir("swords", "r1-A") / "parts.json", sword_parts())
    tip = next(p for p in sword_parts()["parts"] if p["id"] == "blade")["anchors"]["tip"]["origin"]
    cat.submit("swords", 1)
    cat.set_verdict("swords", "r1-A", "ana", "like", "great mass", [
        {"kind": "drag", "n": 1, "part": "blade", "from": gl(tip), "to": gl([tip[0], tip[1], tip[2] + 0.15]), "note": "stretch"}
    ])
    cat.set_verdict("swords", "r1-B", "ana", "cut", "too plain")
    cat.mark_reviewed("swords", 1)

    assert cli.main(["--profile", str(prof_path), "brief", "swords", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["next_round"] == 2 and data["target_variants"] == 3
    assert "r1-A" in data["parent_recipes"] and "r1-B" not in data["parent_recipes"]
    assert data["parent_recipes"]["r1-A"]["name"] == "greatsword"

    assert cli.main(["--profile", str(prof_path), "brief", "swords"]) == 0
    txt2 = capsys.readouterr().out
    assert "arrow +0.150 m along to_tip" in txt2 and '"stretch"' in txt2
    assert "## Parent recipes" in txt2 and '"greatsword"' in txt2


def test_export_copies_use_variants_writes_manifest_and_closes(tmp_path, capsys):
    prof_path = tmp_path / "profile.toml"
    prof_path.write_text(
        '[foundry]\nroot = "."\ncatalog = "cat"\n'
        '[family.weapon]\ntri_budget = 500\nexport_dir = "exported"\n',
        encoding="utf-8",
    )
    cat = Catalog(tmp_path / "cat")
    cat.create("swords", "weapon", "heavy swords")
    cat.new_round("swords", "r1", [recipe("a", "wide", ["r0-A"]), recipe("b", "thin")])
    for vid in ("r1-A", "r1-B"):
        vdir = cat.variant_dir("swords", vid)
        write(vdir / "report.json", {"ok": True, "mesh_hash": f"hash-{vid}", "stats": {"tris": 200, "size": [0.5, 0.1, 2.0]}})
        write(vdir / "parts.json", {"mesh_hash": f"hash-{vid}", "parts": []})
        (vdir / "sheet.png").write_bytes(b"\x89PNG")
        (vdir / "model.glb").write_bytes(b"glTF-binary")
    cat.submit("swords", 1)

    # No 'use' variants yet -> refuses
    assert cli.main(["--profile", str(prof_path), "export", "swords"]) == 1
    assert "no variants marked 'use'" in capsys.readouterr().out

    cat.set_verdict("swords", "r1-A", "ana", "use", "ship it")
    cat.set_verdict("swords", "r1-B", "ana", "cut", "nope")
    cat.mark_reviewed("swords", 1)

    assert cli.main(["--profile", str(prof_path), "export", "swords", "--close"]) == 0
    out_txt = capsys.readouterr().out
    assert "exported 1 variant(s)" in out_txt and "status: done" in out_txt

    dest = tmp_path / "exported" / "swords"
    manifest = read(dest / "manifest.json")
    assert manifest["collection"] == "swords" and len(manifest["variants"]) == 1
    v0 = manifest["variants"][0]
    assert v0["id"] == "r1-A" and v0["mesh_hash"] == "hash-r1-A" and v0["lineage"]["parents"] == ["r0-A"]
    for fname in ("model.glb", "recipe.json", "parts.json", "report.json"):
        assert (dest / "r1-A" / fname).is_file()
    assert not (dest / "r1-B").exists()
    assert cat.collection("swords")["status"] == "done"


def test_review_ui_static_assets_have_toggles_disposal_and_escaping(server):
    html = get(server + "/")[1].decode("utf-8")
    js = get(server + "/static/review.js")[1].decode("utf-8")
    assert 'id="btnturn"' in html and 'id="btnwire"' in html
    assert "disposeTree" in js and "autoRotate" in js and "wireframe" in js
    assert "lin.parents.map(escapeHtml)" in js
    assert 'window.addEventListener("focus"' in js
    assert js.count("let saving = Promise.resolve()") == 1


def test_direct_review_server_serves_anim_bundle(tmp_path):
    (tmp_path / "preview.glb").write_bytes(b"glTF")
    (tmp_path / "anim_sheet.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "anim_report.json").write_text(
        json.dumps({"name": "demo_anim", "clips": [{"name": "Idle", "duration_s": 1.0}]}),
        encoding="utf-8",
    )

    srv = serve(Catalog(tmp_path / "cat"), prof.load(None), port=0, direct_dir=tmp_path)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/direct") as resp:
            info = json.loads(resp.read().decode())
        assert info["active"] is True
        assert info["name"] == "demo_anim"
        assert info["glb"] == "/direct/preview.glb"
        assert info["sheet"] == "/direct/anim_sheet.png"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/direct/preview.glb") as resp:
            assert resp.read() == b"glTF"
    finally:
        srv.shutdown()
        srv.server_close()


def test_b1_animation_round_frame_marks_feedback_and_export(tmp_path):
    cat = Catalog(tmp_path / "catalog")
    cat.create("sword_moves", "animation", "snappy two-handed slashes")
    r_data = cat.new_round(
        "sword_moves",
        "two timing takes",
        [
            {
                "name": "fast_slash",
                "brief": "fast windup",
                "rig": "hero.glb",
                "clips": [{"name": "Slash", "kind": "swing", "frames": 20}],
            },
            {
                "name": "heavy_slash",
                "brief": "heavy windup",
                "rig": "hero.glb",
                "clips": [{"name": "Slash", "kind": "swing", "frames": 30}],
            },
        ],
    )
    assert r_data["variants"] == ["r1-A", "r1-B"]

    # Simulate built artifacts + frame-pinned mark (no parts.json needed!)
    for vid in r_data["variants"]:
        vdir = cat.variant_dir("sword_moves", vid)
        (vdir / "animations.glb").write_bytes(b"glTF")
        (vdir / "events.json").write_text(json.dumps({"clips": {"Slash": []}}), encoding="utf-8")
        (vdir / "sheet.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (vdir / "report.json").write_text(json.dumps({"ok": True, "kind": "animation", "stats": {"clips": 1}}), encoding="utf-8")
    cat.set_status("sword_moves", 1, "built")
    cat.submit("sword_moves", 1)

    cat.set_verdict(
        "sword_moves",
        "r1-A",
        "ana",
        "use",
        comment="good snap",
        marks=[{"kind": "frame", "n": 1, "clip": "Slash", "frame": 12, "note": "hold peak 1 frame longer"}],
    )
    cat.set_status("sword_moves", 1, "reviewed")

    fb = rounds.feedback(cat, "sword_moves", 1)
    txt = rounds.feedback_text(fb)
    assert "Slash @ f12" in txt
    assert "hold peak 1 frame longer" in txt

    exp_dir = tmp_path / "export"
    manifest = cat.export("sword_moves", exp_dir, close=True)
    assert len(manifest["variants"]) == 1
    assert "animations.glb" in manifest["variants"][0]["files"]
    assert "events.json" in manifest["variants"][0]["files"]
    assert (exp_dir / "r1-A" / "animations.glb").is_file()


def test_rounds_status_text_mixed_verdicts_and_failing_variants(tmp_path):
    cat = Catalog(tmp_path / "catalog")
    cat.create("swords", "weapon", "heavy two-handers")

    # Round 1: reviewed with mixed verdicts (use, like, cut + empty/unknown verdict)
    r1 = cat.new_round(
        "swords",
        "first pass",
        [
            {"family": "weapon", "name": "a", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "b", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "c", "parts": [{"id": "b", "part": "block"}]},
        ],
    )
    for vid in r1["variants"]:
        d = cat.variant_dir("swords", vid)
        write(d / "report.json", {"ok": True, "stats": {"tris": 12}, "rules": []})
        (d / "sheet.png").write_bytes(b"\x89PNG fake")
    cat.submit("swords", 1)
    cat.set_verdict("swords", "r1-A", "ana", "use", "great")
    cat.set_verdict("swords", "r1-B", "ana", "like", "nice")
    cat.set_verdict("swords", "r1-B", "sam", "cut", "too thin")
    write(cat.variant_dir("swords", "r1-C") / "verdicts.json", {"sam": {"verdict": ""}})
    cat.mark_reviewed("swords", 1)

    # Round 2: building with two failing variants (failed_rules vs error) and one passing
    cat.new_round(
        "swords",
        "second pass",
        [
            {"family": "weapon", "name": "d", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "e", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "f", "parts": [{"id": "b", "part": "block"}]},
        ],
    )
    write(
        cat.variant_dir("swords", "r2-A") / "report.json",
        {"ok": False, "rules": [{"rule": "tri_budget", "ok": False}, {"rule": "closed", "ok": False}]},
    )
    write(
        cat.variant_dir("swords", "r2-B") / "report.json",
        {"ok": False, "rules": [], "errors": ["boom"]},
    )
    write(cat.variant_dir("swords", "r2-C") / "report.json", {"ok": True, "rules": []})

    txt = rounds.status_text(cat, "swords")
    lines = txt.splitlines()
    assert lines[0] == "swords (weapon, open): heavy two-handers"
    assert "round 1: reviewed, 3 variants; use 1, like 1, cut 1" in lines[1]
    assert "failing:" not in lines[1]
    assert "round 2: building, 3 variants; failing: r2-A (tri_budget, closed); r2-B (error)" in lines[2]


def test_rounds_build_round_animation_bake_one_success_and_error(tmp_path, monkeypatch):
    cat = Catalog(tmp_path / "catalog")
    cat.create("locomotion", "animation", "walk and run cycles")
    profile = prof.load(None)

    cat.new_round(
        "locomotion",
        "round 1",
        [
            {"name": "walk_good", "rig": "rig.glb", "clips": [{"name": "Walk", "kind": "cycle"}]},
            {"name": "walk_bad", "rig": "rig.glb", "clips": [{"name": "Run", "kind": "cycle"}]},
        ],
    )

    def fake_bake(spec_d, vdir, profile=None, base_dir=None, render=True):
        if spec_d["name"] == "walk_bad":
            raise RuntimeError("missing bone pelvis")
        (Path(vdir) / "anim_sheet.png").write_bytes(b"\x89PNG-anim-sheet")
        return {
            "ok": True,
            "name": spec_d["name"],
            "clips": [
                {
                    "name": "Walk",
                    "reach_warnings": ["hand_r overshoot"],
                    "qa": {"qa_warnings": ["foot_slide", "pop_frame"]},
                }
            ],
        }

    compose_calls: list[tuple[Path, list[str]]] = []
    monkeypatch.setattr(rounds.animator, "bake_animations", fake_bake)
    monkeypatch.setattr(
        rounds.sheet,
        "compose_round",
        lambda rdir, vids: compose_calls.append((Path(rdir), list(vids))),
    )

    results = rounds.build_round(cat, profile, "locomotion", 1, render=True)
    by_id = {r["id"]: r for r in results}

    # Variant A succeeded: anim_sheet.png copied -> sheet.png and warnings summed (1 reach + 2 QA = 3)
    assert by_id["r1-A"]["ok"] is True
    assert by_id["r1-A"]["kind"] == "animation"
    assert by_id["r1-A"]["stats"] == {"clips": 1, "warnings": 3}
    vdir_a = cat.variant_dir("locomotion", "r1-A")
    assert (vdir_a / "sheet.png").read_bytes() == b"\x89PNG-anim-sheet"
    assert read(vdir_a / "report.json")["stats"] == {"clips": 1, "warnings": 3}

    # Variant B raised: exception captured into ok=False report
    assert by_id["r1-B"]["ok"] is False
    assert by_id["r1-B"]["kind"] == "animation"
    assert by_id["r1-B"]["errors"] == ["missing bone pelvis"]
    assert read(cat.variant_dir("locomotion", "r1-B") / "report.json")["ok"] is False

    # Round transitioned to built and compose_round was invoked
    assert cat.round("locomotion", 1)["status"] == "built"
    assert compose_calls == [(cat.round_dir("locomotion", 1), ["r1-A", "r1-B"])]
