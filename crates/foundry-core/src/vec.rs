//! Small vector and frame maths matching `foundry/vec.py`.
//!
//! Axes everywhere in the foundry: `x` = right, `y` = forward, `z` = up (metres).

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub type Vec3 = [f64; 3];

#[derive(Debug, Error, Clone, PartialEq)]
pub enum VecError {
    #[error("cannot normalise a zero vector")]
    ZeroVector,
}

#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn length(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
pub fn norm(a: Vec3) -> Result<Vec3, VecError> {
    let n = length(a);
    if n < 1e-12 {
        return Err(VecError::ZeroVector);
    }
    Ok(scale(a, 1.0 / n))
}

#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// An origin and three unit axes. A part is built in its own frame, with its attach
/// point at the origin and `+z` pointing away from whatever it attaches to.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub origin: Vec3,
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
}

pub const IDENTITY: Frame = Frame {
    origin: [0.0, 0.0, 0.0],
    x: [1.0, 0.0, 0.0],
    y: [0.0, 1.0, 0.0],
    z: [0.0, 0.0, 1.0],
};

impl Default for Frame {
    fn default() -> Self {
        IDENTITY
    }
}

impl Frame {
    pub const fn new(origin: Vec3, x: Vec3, y: Vec3, z: Vec3) -> Self {
        Self { origin, x, y, z }
    }

    pub const fn from_origin(origin: Vec3) -> Self {
        Self {
            origin,
            x: IDENTITY.x,
            y: IDENTITY.y,
            z: IDENTITY.z,
        }
    }

    /// A point given in this frame, in the parent's space.
    #[inline]
    pub fn point(&self, local: Vec3) -> Vec3 {
        add(
            self.origin,
            add(
                scale(self.x, local[0]),
                add(scale(self.y, local[1]), scale(self.z, local[2])),
            ),
        )
    }

    /// A direction given in this frame, in the parent's space.
    #[inline]
    pub fn direction(&self, local: Vec3) -> Vec3 {
        add(
            scale(self.x, local[0]),
            add(scale(self.y, local[1]), scale(self.z, local[2])),
        )
    }

    /// `child` is given in this frame; returns it in this frame's parent space.
    pub fn compose(&self, child: &Frame) -> Frame {
        Frame {
            origin: self.point(child.origin),
            x: self.direction(child.x),
            y: self.direction(child.y),
            z: self.direction(child.z),
        }
    }

    /// Turned about its own z by `degrees`.
    pub fn turned(&self, degrees: f64) -> Frame {
        let a = degrees.to_radians();
        let (s, c) = a.sin_cos();
        let x = add(scale(self.x, c), scale(self.y, s));
        let y = add(scale(self.x, -s), scale(self.y, c));
        Frame {
            origin: self.origin,
            x,
            y,
            z: self.z,
        }
    }

    /// Rotated by intrinsic XYZ Euler angles (degrees) about its own x, y, z axes.
    pub fn rotated(&self, rx_deg: f64, ry_deg: f64, rz_deg: f64) -> Frame {
        let mut x = self.x;
        let mut y = self.y;
        let mut z = self.z;
        if rx_deg != 0.0 {
            let a = rx_deg.to_radians();
            let (s, c) = a.sin_cos();
            let ny = add(scale(y, c), scale(z, s));
            let nz = add(scale(y, -s), scale(z, c));
            y = ny;
            z = nz;
        }
        if ry_deg != 0.0 {
            let a = ry_deg.to_radians();
            let (s, c) = a.sin_cos();
            let nz = add(scale(z, c), scale(x, s));
            let nx = add(scale(z, -s), scale(x, c));
            z = nz;
            x = nx;
        }
        if rz_deg != 0.0 {
            let a = rz_deg.to_radians();
            let (s, c) = a.sin_cos();
            let nx = add(scale(x, c), scale(y, s));
            let ny = add(scale(x, -s), scale(y, c));
            x = nx;
            y = ny;
        }
        Frame {
            origin: self.origin,
            x,
            y,
            z,
        }
    }
}

/// A right-handed frame whose z is `z`, with x as close to `x_hint` as possible.
pub fn frame_from_z(origin: Vec3, z: Vec3, mut x_hint: Vec3) -> Result<Frame, VecError> {
    let z = norm(z)?;
    if dot(z, norm(x_hint)?).abs() > 0.999 {
        x_hint = if z[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
    }
    let x = norm(sub(x_hint, scale(z, dot(x_hint, z))))?;
    let y = cross(z, x);
    Ok(Frame { origin, x, y, z })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_rejects_zero() {
        assert_eq!(norm([0.0, 0.0, 0.0]), Err(VecError::ZeroVector));
    }

    #[test]
    fn turned_and_rotated_preserve_orthonormality() {
        let f = IDENTITY.turned(90.0);
        assert!((f.x[0]).abs() < 1e-12 && (f.x[1] - 1.0).abs() < 1e-12);
        assert!((f.y[0] + 1.0).abs() < 1e-12 && (f.y[1]).abs() < 1e-12);

        let r = IDENTITY.rotated(40.0, 0.0, 0.0);
        let rad = 40.0_f64.to_radians();
        assert!((r.z[1] + rad.sin()).abs() < 1e-12);
        assert!((r.z[2] - rad.cos()).abs() < 1e-12);
    }
}
