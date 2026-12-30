# Dual-Torus Vortex & Gravitational Lens Visualizations

First-principles Python + NumPy + Cairo volumetric and geodesic renderers separating two distinct physical mechanisms that produce **dual-torus / dual-lobe** appearances in physics—without painted wireframes or ad-hoc flow textures:

1. **Flat-Space Anti-Helmholtz Quadrupole Spindle-Cusp Plasma (Electrodynamics & MHD):** how two opposing coaxial coils create an exact 3D magnetic null $\mathbf{B}(0) = \mathbf{0}$ at the center, trapping a high-pressure central plasma core while driving radial outward ejection along the equatorial neutral plane ($z = 0$) and counter-rotating helical return down two tapering polar vortex cones.
2. **General-Relativistic Optical Lensing (Schwarzschild Null Geodesics):** how a spherically symmetric black hole warps a continuous background sky into an apparent indented dual-lobe silhouette inside the Einstein ring while forming the relativistic $n = 1$ photon ring.

---

## 1. Anti-Helmholtz Quadrupole Dual Torus (3D MHD Spindle-Cusp Vortex)

![Anti-Helmholtz Quadrupole Dual Torus](assets/anti-helmholtz-dual-torus.gif)

### Physical Model (`scripts/render_anti_helmholtz_dual_torus.py`)

- **Natural Central Core from Biot–Savart Magnetic Null ($\mathbf{B}(0) = \mathbf{0}$):**
  Evaluates the exact cylindrical magnetic field (via complete elliptic integrals $K(m), E(m)$ computed by vectorized Arithmetic–Geometric Mean) of an external Maxwell Anti-Helmholtz opposing coil pair ($d_c = \frac{\sqrt{3}}{2}a_c$, currents $\mp I$):

```math
\mathbf{B}_{\mathrm{AH}}(\rho, z) = \nabla \times \big[(A_\phi^- - A_\phi^+)\mathbf{e}_\phi\big] \approx B'(\rho\,\mathbf{e}_\rho - 2z\,\mathbf{e}_z)
```

  Because the opposing coil fields cancel at the geometric center, $`\mathbf{B}_{\mathrm{AH}}(0,0,0) = \mathbf{0}`$ is a unique 3D quadrupole magnetic null and $`|\mathbf{B}_{\mathrm{AH}}|`$ increases monotonically outward in all directions. Under magnetostatic pressure balance $`P(\mathbf{x}) + |\mathbf{B}_{\mathrm{AH}}(\mathbf{x})|^2 / (2\mu_0) = P_0`$, plasma density naturally peaks at the origin without arbitrary coordinate blobs.

- **Conical Polar Vortex Funnels & Equatorial Inertial Plane ($\nabla \cdot (n\mathbf{u}) = 0$):**
  Inside the spherical crystal containment boundary ($r \le R_p$), the axisymmetric quadrupole cusp streamfunction

```math
\Psi(\rho, z) = -\Psi_0\,\rho^2 z\,\frac{r_0^3}{(r^2 + r_0^2)^{3/2}}\left(1 - \frac{r^2}{R_p^2}\right), \qquad n\,\mathbf{u}_p = \frac{1}{\rho}\nabla\Psi \times \mathbf{e}_\phi
```

  yields an inner funnel profile $\rho_{\text{in}}(z) \propto \frac{|z|}{\sqrt{1 - z^2/R_p^2}}$—two apex-to-apex hyperbolic V-cones flaring into circular polar mouths at $|z| \to R_p$ and tapering monotonically down to a pinpoint entering the central null core—paired with an equatorial ring-cusp sheet at $z = 0$:
  - **Inertial-plane outward ejection ($z = 0$):** $u_\rho > 0$ ejects plasma radially outward from the central core to the equatorial rim.
  - **Outer dome return ($r \to R_p$):** flow splits north and south, sweeping poleward up and down the outer spherical dome.
  - **Conical vortex implosion ($\rho \to 0$):** $u_z < 0$ (top) and $u_z > 0$ (bottom) draw flow back into the polar vortex mouths and straight down/up the tapering cones into the central core.

- **Counter-Rotation & True 3D Lagrangian Streaklines:**
  Crossing a radial ambipolar core electric field $\mathbf{E} \propto \mathbf{r}$ with the Anti-Helmholtz quadrupole field ($`\mathbf{u}_\phi \propto (\mathbf{E} \times \mathbf{B}_{\mathrm{AH}})/B^2`$) counter-rotates the upper ($+\phi$) and lower ($-\phi$) hemispheres while vanishing identically on the $z = 0$ neutral midplane. Rather than painting separate Eulerian sine stripes onto each region, tapered Lagrangian comet-streaklines are advected along the exact $(3, 1)$ closed torus-knot streamline invariant

```math
\Phi_0(\mathbf{x}) = \mathrm{sgn}(z)\,\phi - \tilde{\phi}(\rho, |z|) - Q\,\theta_p(\rho, |z|), \qquad \mathbf{u}(\mathbf{x}) \cdot \nabla\Phi_0 \equiv 0
```

  locking toroidal and poloidal spin along every 3D particle pathline (`0.39%` max relative 360° advection PDE residual, verified across all 8 directional components by 2D Lucas–Kanade pixel optical flow).

---

## 2. Schwarzschild Black Hole Dual-Lobe Gravitational Lens

![Schwarzschild Black Hole Dual-Lobe Gravitational Lens](assets/schwarzschild-dual-lobe-lens.gif)

### Physical Model (`scripts/render_schwarzschild_lens.py`)

- **Exact Null Geodesics in the Schwarzschild Metric:**
  Integrates photon trajectories in Binet form ($u = 1/r$) via 180-step symplectic leapfrog with $16\times$ subpixel supersampling across the photon-sphere turning region ($r_{\text{ph}} = \frac{3}{2}r_s$, critical impact parameter $b_{\text{crit}} = \frac{3\sqrt{3}}{2}r_s \approx 2.598\,r_s$):

```math
\frac{d^2 u}{d\varphi^2} + u = \frac{3}{2}\,r_s\,u^2
```

- **Why an Apparent Dual-Lobe Silhouette Emerges Optically:**
  Under gravitational deflection onto a background sky plane at distance $D$,

```math
\mathbf{x}_{\mathrm{src}} = \mathbf{x}\left(1 - \frac{R_E^2}{r^2}\right), \qquad R_E = \sqrt{2 r_s D}
```

  - The source horizon $y_{\text{src}} = 0$ maps to $y\,\big(1 - R_E^2/r^2\big) = 0$—the union of the equatorial line $y = 0$ and the Einstein circle $r = R_E$, pinching into sharp cusps at $(\pm R_E, 0)$.
  - Inside the Einstein ring ($b_{\text{crit}} < r < R_E$), $(1 - R_E^2/r^2) < 0$ inverts the upper and lower background hemispheres into two nested inner domes around the black hole shadow ($b < b_{\text{crit}}$) and the emergent $n = 1$ inner photon ring.
  - Geodesic integration and background projection are ported faithfully from [`s0xDk/ghostty-blackhole`](https://github.com/s0xDk/ghostty-blackhole) (`blackhole.glsl`, Pure Lens preset) over an iso-luminous twilight sky gradient that preserves exact circular shadow geometry.

---

## Reproducing the Animations

### Requirements

- Linux / macOS with Python 3.10+
- `numpy`, `pycairo`, `PyGObject` (`Pango`, `PangoCairo` via `gi.repository`)
- `ffmpeg` (for 2-pass custom-palette GIF encoding)

### Run Verification & Render

```bash
# 1. Run 360-deg advection PDE + 8-component 2D Lucas-Kanade optical-flow verification & test frames
OMP_NUM_THREADS=1 python3 scripts/render_anti_helmholtz_dual_torus.py test

# 2. Render the 120-frame @ 24 fps 3D Anti-Helmholtz dual-torus GIF (uses multiprocessing)
OMP_NUM_THREADS=1 python3 scripts/render_anti_helmholtz_dual_torus.py gif assets/anti-helmholtz-dual-torus.gif 120 24

# 3. Render a test frame or the 96-frame @ 24 fps Schwarzschild gravitational lens GIF
python3 scripts/render_schwarzschild_lens.py test
python3 scripts/render_schwarzschild_lens.py gif assets/schwarzschild-dual-lobe-lens.gif 96 24
```

## Acknowledgments & References

- **Dual-torus topology & conceptual inspiration:** Nassim Haramein and the [International Space Federation (ISF)](https://spacefed.com/), whose dual-torus / counter-rotating flow depictions (e.g., N. Haramein & E. A. Rauscher, *The Origin of Spin*) inspired the 3D dual-torus visualization.
- **Schwarzschild GLSL geodesic reference:** [`s0xDk/ghostty-blackhole`](https://github.com/s0xDk/ghostty-blackhole) (`blackhole.glsl`).
- **Spindle-cusp & Anti-Helmholtz MHD equilibrium:** H. Grad, *Theory of Cusp Geometries* (NYU Courant Institute / AEC Reports); Maxwell quadrupole coil geometry ($d = \frac{\sqrt{3}}{2}a$).
