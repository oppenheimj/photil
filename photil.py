import argparse
import sys
from pathlib import Path

DEFAULT_BASE_DIR = Path(".")


def format_size(size_bytes):
    """Return a human-readable file size string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def find_orphaned_raws(year_dir):
    """Find .CR3 files in year_dir/raw/ with no matching .JPG in year_dir.

    Returns a sorted list of Path objects for the orphaned raw files.
    """
    raw_dir = year_dir / "raw"

    jpg_stems = {
        f.stem for f in year_dir.iterdir() if f.suffix.lower() == ".jpg"
    }
    # Build {stem: actual_path} so we use the real on-disk filename
    raw_by_stem = {
        f.stem: f for f in raw_dir.iterdir() if f.suffix.lower() == ".cr3"
    }

    orphaned_stems = raw_by_stem.keys() - jpg_stems
    return sorted(raw_by_stem[s] for s in orphaned_stems)


def delete_files(files, *, quiet=False):
    """Delete a list of Path objects, printing each unless quiet."""
    for f in files:
        f.unlink()
        if not quiet:
            print(f"  Deleted: {f.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Delete orphaned .CR3 raw files that have no matching .JPG."
    )
    parser.add_argument("year", help="Year folder to process (e.g. 2025)")
    parser.add_argument(
        "-d",
        "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Base photos directory (default: current directory)",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Show what would be deleted without actually deleting",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress per-file output; only show summary",
    )
    args = parser.parse_args()

    year_dir = args.base_dir / args.year
    raw_dir = year_dir / "raw"

    if not year_dir.is_dir():
        sys.exit(f"Error: year directory does not exist: {year_dir}")
    if not raw_dir.is_dir():
        sys.exit(f"Error: raw directory does not exist: {raw_dir}")

    orphans = find_orphaned_raws(year_dir)

    if not orphans:
        print(f"No orphaned raw files found in {year_dir}. Nothing to do.")
        return

    total_size = sum(f.stat().st_size for f in orphans)

    # --- Summary ---
    print(f"\n  Year:   {args.year}")
    print(f"  Raws:   {len(orphans)} orphaned .CR3 file(s)")
    print(f"  Space:  {format_size(total_size)}\n")

    if not args.quiet:
        for f in orphans:
            print(f"  {'[DRY RUN] ' if args.dry_run else ''}Would delete: {f.name}")
        print()

    if args.dry_run:
        print("Dry run — no files were deleted.")
        return

    answer = input(f"Delete {len(orphans)} file(s) ({format_size(total_size)})? [y/N] ")
    if answer.strip().lower() != "y":
        print("Aborted.")
        return

    delete_files(orphans, quiet=args.quiet)
    print(f"\nDone. Deleted {len(orphans)} file(s), freed {format_size(total_size)}.")


if __name__ == "__main__":
    main()