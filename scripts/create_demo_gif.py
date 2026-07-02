from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "http://127.0.0.1:8501/"


def require_capture_dependencies() -> tuple[object, object, object]:
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "Missing Playwright. Install local demo dependencies with:\n"
            "  python3 -m pip install playwright pillow\n"
            "  python3 -m playwright install chromium"
        ) from exc

    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Missing Pillow. Install it with: python3 -m pip install pillow") from exc

    return sync_playwright, (PlaywrightTimeoutError, PlaywrightError), Image


def write_gif_with_pillow(image_module: object, frame_paths: list[Path], output_path: Path, duration_ms: int) -> None:
    palette_mode = getattr(getattr(image_module, "Palette", None), "ADAPTIVE", getattr(image_module, "ADAPTIVE", 1))
    images = [image_module.open(path).convert("P", palette=palette_mode) for path in frame_paths]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def compress_gif_with_ffmpeg(input_path: Path, output_path: Path, fps: int, width: int) -> bool:
    if shutil.which("ffmpeg") is None:
        return False

    palette_path = output_path.with_suffix(".palette.png")
    temp_path = output_path.with_suffix(".compressed.gif")
    filter_spec = f"fps={fps},scale={width}:-1:flags=lanczos"

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(input_path), "-vf", f"{filter_spec},palettegen", str(palette_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-i",
            str(palette_path),
            "-lavfi",
            f"{filter_spec} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
            str(temp_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    temp_path.replace(output_path)
    palette_path.unlink(missing_ok=True)
    return True


def add_capture_styles(page: object) -> None:
    page.add_style_tag(
        content="""
        header, footer, #MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"] {
          display: none !important;
          visibility: hidden !important;
        }
        .block-container {
          padding-top: 2rem !important;
        }
        """
    )


def capture_frame(page: object, frame_dir: Path, frames: list[Path], name: str, repeats: int = 2) -> None:
    frame_path = frame_dir / f"{len(frames):03d}_{name}.png"
    page.screenshot(path=str(frame_path), full_page=False)
    frames.append(frame_path)
    for _ in range(max(repeats - 1, 0)):
        duplicate_path = frame_dir / f"{len(frames):03d}_{name}_hold.png"
        shutil.copyfile(frame_path, duplicate_path)
        frames.append(duplicate_path)


def scroll_and_capture(page: object, frame_dir: Path, frames: list[Path], delta_y: int, steps: int, prefix: str) -> None:
    step = delta_y / steps
    for idx in range(steps):
        page.mouse.wheel(0, step)
        page.wait_for_timeout(180)
        capture_frame(page, frame_dir, frames, f"{prefix}_{idx}", repeats=1)


def drag_slider(page: object, slider_index: int, target_fraction: float) -> None:
    sliders = page.locator('div[data-testid="stSlider"]')
    if sliders.count() <= slider_index:
        return

    slider = sliders.nth(slider_index)
    box = slider.bounding_box()
    if not box:
        return

    start_x = box["x"] + box["width"] * 0.55
    target_x = box["x"] + box["width"] * target_fraction
    y = box["y"] + box["height"] * 0.55
    page.mouse.move(start_x, y)
    page.mouse.down()
    page.mouse.move(target_x, y, steps=8)
    page.mouse.up()
    page.wait_for_timeout(700)


def record_demo(args: argparse.Namespace) -> None:
    sync_playwright, playwright_errors, image_module = require_capture_dependencies()

    output_path = (ROOT / args.output).resolve()
    frame_dir = (ROOT / args.frames_dir).resolve()
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_dir.glob("*.png"):
        old_frame.unlink()

    assets_dir = output_path.parent
    assets_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except playwright_errors as exc:
            raise SystemExit(
                "Chromium is not installed for Playwright. Run:\n"
                "  python3 -m playwright install chromium"
            ) from exc

        page = browser.new_page(viewport={"width": args.width, "height": args.height}, device_scale_factor=1)
        try:
            page.goto(args.url, wait_until="networkidle", timeout=60_000)
            page.wait_for_selector("text=Decision-Focused Product Personalization", timeout=60_000)
        except playwright_errors as exc:
            browser.close()
            raise SystemExit(
                f"Could not load {args.url}.\n"
                "Start the app first with: streamlit run app/streamlit_app.py"
            ) from exc

        add_capture_styles(page)
        page.wait_for_timeout(1_000)

        capture_frame(page, frame_dir, frames, "overview", repeats=5)
        page.screenshot(path=str(assets_dir / "overview.png"), full_page=False)

        scroll_and_capture(page, frame_dir, frames, delta_y=620, steps=6, prefix="strategy")
        capture_frame(page, frame_dir, frames, "strategy_controls", repeats=3)

        drag_slider(page, slider_index=0, target_fraction=0.82)
        capture_frame(page, frame_dir, frames, "revenue_adjusted", repeats=2)
        drag_slider(page, slider_index=2, target_fraction=0.78)
        capture_frame(page, frame_dir, frames, "repetition_adjusted", repeats=3)

        scroll_and_capture(page, frame_dir, frames, delta_y=620, steps=5, prefix="shelf")
        page.screenshot(path=str(assets_dir / "personalized_shelf.png"), full_page=False)
        capture_frame(page, frame_dir, frames, "personalized_shelf", repeats=5)

        scroll_and_capture(page, frame_dir, frames, delta_y=760, steps=6, prefix="comparison")
        page.screenshot(path=str(assets_dir / "decision_comparison.png"), full_page=False)
        capture_frame(page, frame_dir, frames, "decision_comparison", repeats=7)

        browser.close()

    write_gif_with_pillow(image_module, frames, output_path, args.frame_duration_ms)
    if args.ffmpeg:
        compress_gif_with_ffmpeg(output_path, output_path, fps=args.fps, width=args.width)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {output_path.relative_to(ROOT)} ({size_mb:.1f} MB)")
    print("Also wrote screenshot placeholders:")
    print(f"  {assets_dir.relative_to(ROOT) / 'overview.png'}")
    print(f"  {assets_dir.relative_to(ROOT) / 'personalized_shelf.png'}")
    print(f"  {assets_dir.relative_to(ROOT) / 'decision_comparison.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record a short README demo GIF for the Streamlit app.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Running Streamlit app URL.")
    parser.add_argument("--output", default="assets/demo.gif", help="Output GIF path.")
    parser.add_argument("--frames-dir", default="assets/demo_frames", help="Temporary screenshot frame directory.")
    parser.add_argument("--width", type=int, default=1100, help="Capture viewport width.")
    parser.add_argument("--height", type=int, default=760, help="Capture viewport height.")
    parser.add_argument("--frame-duration-ms", type=int, default=420, help="GIF frame duration.")
    parser.add_argument("--fps", type=int, default=8, help="ffmpeg compression FPS.")
    parser.add_argument("--ffmpeg", action="store_true", help="Use ffmpeg for additional GIF compression when installed.")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        record_demo(parse_args())
    except subprocess.CalledProcessError as exc:
        print(f"ffmpeg compression failed: {exc}", file=sys.stderr)
        sys.exit(1)
