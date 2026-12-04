"""Single-polygon comparison with Symeonidou et al., Eq. (14), axial pivot."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import hologram_utility as h
from PSNR import calculate_psnr, calculate_ssim


CASES = [(0, 0), (45, 45), (0, 1), (0, -1), (30, 29), (45, 44), (45, 42), (45, 40)]
PROJECTION_CASES = [(0, 0), (0, 1), (0, 30), (0, 45), (45, 44), (45, 30), (45, 0)]
PITCH, WAVELENGTH = 4.5e-3, 530e-6


def main():
    base = Path(__file__).resolve().parents[1] / "debug_experiment/cubic/single_triangle"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dispersion-projection", action="store_true",
                        help="Compare the carrier-centered map with forward-branch projection.")
    parser.add_argument("--pivot-z", type=float, default=2.0)
    parser.add_argument("--case", nargs=2, type=int, metavar=("INPUT_DEG", "RELATIVE_DEG"),
                        help="Run one relative rotation and compare with the corresponding Original.")
    args = parser.parse_args()
    cases = PROJECTION_CASES if args.dispersion_projection else CASES
    if args.output is None:
        if args.dispersion_projection:
            from datetime import datetime, timedelta, timezone
            day = datetime.now(timezone(timedelta(hours=9))).date().isoformat()
            args.output = Path(__file__).resolve().parents[1] / "seminar/research_progress" / day / "dispersion_projection"
        else:
            args.output = base / "global_rotation_20261128"
    if args.case is not None:
        start, delta = args.case
        target = start + delta
        if not (-45 <= start <= 45 and -45 <= target <= 45):
            parser.error("Input and comparison Original angles must be within -45 to 45 degrees.")
        cases = [(start, target)]
    z = args.pivot_z
    requested_output = args.output
    run = 1
    while True:
        try:
            args.output.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            run += 1
            args.output = requested_output.with_name(f"{requested_output.name}_{run:02d}")
    print(f"Output: {args.output}", flush=True)

    def original(angle):
        return np.load(base / "original/npy" / f"{angle+45:03d}_{angle:+03d}.npy")

    ny, nx = original(0).shape
    u = np.fft.fftshift(np.fft.fftfreq(nx * 2, PITCH))
    v = -np.fft.fftshift(np.fft.fftfreq(ny * 2, PITCH))
    U, V = np.meshgrid(u, v)
    k = 1 / WAVELENGTH
    W = np.sqrt(k*k - U*U - V*V)
    H = np.exp(2j * np.pi * z * W)
    rows = []
    dispersion_rows = []
    interpolators = {}
    for index, (start, target) in enumerate(cases, 1):
        source, ref = original(start), original(target)
        padded = h.FFT(h.padding(source, ny, nx))
        if start not in interpolators:
            interpolators[start] = [
                RegularGridInterpolator((v, u), data, method="cubic",
                                        solver_args={"rtol": 1e-10, "atol": 0},
                                        bounds_error=False, fill_value=0)
                for data in (padded * H, padded)
            ]
        delta = target - start
        c, s = np.cos(np.deg2rad(delta)), np.sin(np.deg2rad(delta))
        stem = f"{index:02d}_{start:+03d}_to_{target:+03d}"
        fields = [ref]
        methods = ("carrier", "eq14", "projected") if args.dispersion_projection else ("carrier", "eq14")
        titles = ["Original", "Carrier-shift baseline", "Eq. (14)"]
        if args.dispersion_projection:
            titles.append("Carrier-centered projection")
        for method in methods:
            interp = interpolators[start][0 if method == "carrier" else 1]
            if method == "projected":
                alpha = c*U - s*(W-k)
                gamma_raw = s*U + c*(W-k) + k
                radicand = k*k - alpha*alpha - V*V
                gamma = np.sqrt(np.maximum(radicand, 0))
                Z = W
                jac = np.abs(c + s*U/W)
                dw = np.where(radicand >= 0, gamma-gamma_raw, np.nan)
            else:
                # Keep the historical carrier baseline; Eq. (14) uses R.T
                # for the active vertex rotation in the projection comparison.
                map_s = -s if args.dispersion_projection and method == "eq14" else s
                X = U - k*map_s if method == "carrier" else U
                Z = np.sqrt(np.maximum(k*k - X*X - V*V, 0))
                alpha = c*X + map_s*Z
                gamma = -map_s*X + c*Z
                jac = np.abs(c - map_s*np.divide(X, Z, out=np.zeros_like(Z), where=Z>0))
            in_band = (alpha >= u.min()) & (alpha <= u.max())
            valid = in_band & (Z > 0) & (gamma > 0)
            if method == "projected":
                np.save(args.output / f"{stem}_delta_w.npy", dw)
                samples = dw[valid]
                dispersion_rows.append(dict(case=index, input_deg=start, target_deg=target,
                                            max_abs_per_mm=np.max(np.abs(samples)),
                                            rms_per_mm=np.sqrt(np.mean(samples**2)),
                                            sampled_points=samples.size))
                dw_fig, dw_ax = plt.subplots(layout="constrained")
                scale = np.nanmax(np.abs(dw)) or 1
                mesh = dw_ax.pcolormesh(u, v, dw, shading="auto", cmap="coolwarm",
                                       vmin=-scale, vmax=scale)
                dw_ax.set(xlabel="u (1/mm)", ylabel="v (1/mm)", title=f"Delta w | {start} to {target} deg")
                dw_fig.colorbar(mesh, ax=dw_ax, label="Delta w (1/mm)")
                dw_fig.savefig(args.output / f"{stem}_delta_w.png", dpi=150)
                plt.close(dw_fig)
            mapped = np.zeros_like(padded)
            mapped[valid] = interp(np.column_stack((V[valid], alpha[valid]))) * jac[valid]
            if method != "carrier":
                # Evaluate propagation at the mapped physical frequency.
                mapped[valid] *= np.exp(2j * np.pi * z * gamma[valid])
            result = h.cutting(h.IFFT(mapped * H.conj()), ny, nx)
            if not np.isfinite(result).all():
                raise ValueError(f"Nonfinite output: {stem} {method}")
            np.save(args.output / f"{stem}_{method}.npy", result)
            fields.append(result)
            a, b = np.abs(ref), np.abs(result)
            span = np.ptp(a)
            a_norm, b_norm = (a-a.min())/span, (b-a.min())/span
            err = np.linalg.norm(result-ref) / np.linalg.norm(ref)
            rows.append(dict(case=index, input_deg=start, target_deg=target,
                             map_deg=-delta if args.dispersion_projection and method == "eq14" else delta,
                             method=method, pivot_z_mm=z,
                             psnr_db=calculate_psnr(a_norm, b_norm),
                             ssim=calculate_ssim(a_norm, b_norm),
                             complex_relative_error=err,
                             out_of_band_fraction=1-in_band.mean(),
                             output_input_frobenius_ratio=np.linalg.norm(result)/np.linalg.norm(source),
                             output_input_energy_ratio=(np.linalg.norm(result)/np.linalg.norm(source))**2))
            if delta == 0 and err > 1e-8:
                raise RuntimeError(f"Zero rotation failed: {stem} {method}: {err}")
        fig, axes = plt.subplots(2, len(fields), figsize=(3.3*len(fields), 7), layout="constrained")
        fft_ref = np.abs(h.FFT(ref)).max()
        reconstructed = [np.abs(h.cutting(h.IFFT(h.FFT(h.padding(g, ny, nx))*H), ny, nx))
                         for g in fields]
        for j, (title, field, image) in enumerate(zip(titles, fields, reconstructed)):
            fft_db = 20*np.log10(np.maximum(np.abs(h.FFT(field))/fft_ref, 1e-12))
            axes[0, j].imshow(fft_db, cmap="magma", vmin=-80, vmax=0)
            axes[0, j].set_title(title + " FFT")
            axes[1, j].imshow(image, cmap="gray", vmin=0, vmax=reconstructed[0].max())
            axes[1, j].set_title(f"Reconstruction at z={z:g} mm")
            for ax in axes[:, j]:
                ax.axis("off")
        fig.savefig(args.output / f"{stem}_comparison.png", dpi=160)
        plt.close(fig)
        print(stem, flush=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if dispersion_rows:
        with (args.output / "delta_w_metrics.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(dispersion_rows[0]))
            writer.writeheader()
            writer.writerows(dispersion_rows)


if __name__ == "__main__":
    main()
