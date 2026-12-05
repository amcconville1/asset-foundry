//! Application shell for asset-foundry: profiles, Blender bridge, plugins, sheets, catalog, review server, and bench.

pub mod anim_run;
pub mod assemble;
pub mod bench;
pub mod blender;
pub mod build;
pub mod catalog;
pub mod font8x8;
pub mod guide;
pub mod plugin;
pub mod profile;
pub mod review;
pub mod rig_run;
pub mod rounds;
pub mod sheet;
pub mod style;
pub mod util;

pub fn core_version() -> &'static str {
    foundry_core::crate_version()
}

#[cfg(test)]
mod tests {
    use super::core_version;

    #[test]
    fn app_links_core() {
        assert_eq!(core_version(), env!("CARGO_PKG_VERSION"));
    }
}
