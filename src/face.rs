//! Where a face's eyelids and lips sit.
//!
//! Lids wrap the eyeball: their skin lies on a sphere a little larger than
//! the eyeball, round its centre, from the socket's opening on the head in
//! to the lid margin, an almond round the visible eye, and tucks in behind
//! it. The upper and lower lid each turn on a joint at the eyeball's centre,
//! so a blink slides the lid over the eyeball without cutting into it.

use glam::DVec3;

use crate::file::{Part, Socket};
use crate::geometry::{Spine, phi_of, surface_at, surface_normal};

/// A lidded eyeball's centre sits this many of its radii in from the
/// middle of the socket's opening, so its front just clears the head and
/// the lids wrap it.
pub const LID_EYE_SET: f64 = 0.8;
/// Radius of the sphere the lid margin lies on, against the eyeball's.
pub const LID_GAP: f64 = 1.14;
/// Least radius, against the eyeball's, of any lid ring that slides over
/// the front of the eye as it closes: clear of a domed iris and pupil.
pub const LID_CLEAR: f64 = 1.07;
/// The lid margin, round the visible eye: its half-angle across, seen from
/// the eyeball's centre, and how far it opens up and down when fully open,
/// in radians (50, 40 and 28 degrees).
pub const MARGIN_SIDE: f64 = 0.872_664_63;
pub const MARGIN_UP: f64 = 0.698_131_7;
pub const MARGIN_DOWN: f64 = 0.488_692_19;
/// tan of [`MARGIN_SIDE`], written out so every build agrees.
const TAN_SIDE: f64 = 1.191_753_592_594_21;
/// How much higher the margin's outer corner sits than its inner one,
/// against its half-width.
pub const MARGIN_TILT: f64 = 0.12;
/// How far past each other the lids close, against the lower lid's height.
const CLOSE_PAST: f64 = 0.3;

/// An eye with lids: where its eyeball sits, and its axes.
#[derive(Debug, Clone, Copy)]
pub struct EyeLayout {
    /// The eyeball's centre and radius.
    pub centre: DVec3,
    pub radius: f64,
    /// Out of the head through the eye, toward the eye's outer corner, and up.
    pub forward: DVec3,
    pub side: DVec3,
    pub up: DVec3,
    /// How far the margin opens above and below the eye's middle, radians.
    pub theta_up: f64,
    pub theta_down: f64,
}

/// The layout of the left eye of socket `socket`, cut into `host`, whose
/// eyeball has `size` times the socket's radius and whose lids are `open`
/// (0 to 1) of the way open.
pub fn eye_layout(host: &Part, socket: &Socket, size: f64, open: f64) -> EyeLayout {
    let spine = Spine::new(&host.spine);
    let phi = phi_of(host, &spine, socket.t, socket.angle_deg);
    let at = surface_at(host, &spine, socket.t, phi);
    let forward = surface_normal(host, &spine, socket.t, phi);
    let r = size * socket.half[0];
    // Up: along the head's spine, square to the way out.
    let tangent = spine.frame(socket.t).tangent;
    let up = (tangent - forward * tangent.dot(forward)).normalize_or(DVec3::Y);
    let side = up.cross(forward).normalize();
    EyeLayout {
        centre: at - forward * (LID_EYE_SET * r),
        radius: r,
        forward,
        side,
        up,
        theta_up: MARGIN_UP * open,
        theta_down: MARGIN_DOWN * (0.6 + 0.4 * open),
    }
}

impl EyeLayout {
    /// The direction from the eyeball's centre to the lid margin in the
    /// direction `dir` round the eye (square to `forward`), with the
    /// margin's angle from `forward` scaled by `scale`.
    pub fn margin_dir(&self, dir: DVec3, scale: f64) -> DVec3 {
        let (x, y) = (dir.dot(self.side), dir.dot(self.up));
        let psi = y.atan2(x);
        let theta_y = if psi >= 0.0 { self.theta_up } else { self.theta_down };
        let mx = TAN_SIDE * psi.cos();
        let my = theta_y.tan() * psi.sin() + MARGIN_TILT * TAN_SIDE * psi.cos() * 0.5;
        let theta = (mx * mx + my * my).sqrt().atan() * scale;
        let around = my.atan2(mx);
        self.forward * theta.cos() + (self.side * around.cos() + self.up * around.sin()) * theta.sin()
    }

    /// The axes the upper and lower lid joints turn about to close the eye,
    /// and how far each turns to close it, in radians.
    pub fn blink(&self) -> ([DVec3; 2], [f64; 2]) {
        let axis = self.up.cross(self.forward).normalize();
        let meet = -CLOSE_PAST * self.theta_down;
        ([axis, -axis], [self.theta_up - meet, self.theta_down + meet])
    }
}
