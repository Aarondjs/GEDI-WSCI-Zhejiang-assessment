from __future__ import annotations

"""Run published WSCI analysis stages against a separate private workspace.

No data are bundled with this repository. The private project root must remain
outside the repository so restricted inventory records and plot locations
cannot be committed accidentally.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        required=True,
        help="Private working directory containing authorized inputs and outputs.",
    )
    parser.add_argument(
        "--phase",
        required=True,
        choices=(
            "extract",
            "exploratory",
            "primary",
            "nested",
            "quality",
            "repeated-partitions",
            "shapley",
            "aspect",
            "support-sensitivity",
            "statistics",
        ),
    )
    parser.add_argument(
        "--wsci-folder-name",
        default="WSCI_FUSION_V2_TILES",
        help="Folder name, within the private root, containing original quarterly tiles.",
    )
    parser.add_argument(
        "--no-gdb-export",
        action="store_true",
        help="Skip optional ArcGIS File Geodatabase outputs during extraction.",
    )
    return parser.parse_args()


def require_external_private_root(project_root: Path) -> Path:
    root = project_root.expanduser().resolve()
    repository = Path(__file__).resolve().parents[1]
    if root == repository or repository in root.parents:
        raise ValueError(
            "The private project root must be outside the public repository. "
            "This prevents restricted records from entering a Git commit."
        )
    if not root.is_dir():
        raise FileNotFoundError(root)
    return root


def main() -> int:
    args = parse_args()
    root = require_external_private_root(args.project_root)

    if args.phase == "extract":
        import extract_wsci_to_plots as extraction

        extraction.run_pipeline(
            project_root=root,
            wsci_folder_name=args.wsci_folder_name,
            export_gdb=not args.no_gdb_export,
        )
        return 0

    if args.phase == "exploratory":
        import analyze_wsci_plot_relationships as exploratory

        exploratory.run_analysis(root, export_gdb=False)
        return 0

    if args.phase == "primary":
        import paper_final_wsci_analysis as primary

        primary.run_paper_final_analysis(root)
        return 0

    if args.phase == "nested":
        import paper_final_nested_model_comparison as nested

        nested.run(root)
        return 0

    if args.phase == "quality":
        import paper_final_quality_estimator_sensitivity as sensitivity

        sensitivity.run(root)
        return 0

    if args.phase == "repeated-partitions":
        import paper_final_repeated_spatial_partition_sensitivity as repeated

        repeated.run(root)
        return 0

    if args.phase == "shapley":
        import paper_final_shapley_1000_bootstrap as shapley

        shapley.run(root)
        return 0

    if args.phase == "aspect":
        import paper_final_aspect_codebook_analysis as aspect

        aspect.run_aspect_codebook_analysis(root)
        return 0

    if args.phase == "support-sensitivity":
        import wsci_scale_matching_sensitivity as support

        support.run_scale_matching_sensitivity(root)
        return 0

    if args.phase == "statistics":
        import analyze_wsci_plot_relationships as exploratory
        import paper_final_aspect_codebook_analysis as aspect
        import paper_final_nested_model_comparison as nested
        import paper_final_quality_estimator_sensitivity as sensitivity
        import paper_final_repeated_spatial_partition_sensitivity as repeated
        import paper_final_shapley_1000_bootstrap as shapley
        import paper_final_wsci_analysis as primary

        exploratory.run_analysis(root, export_gdb=False)
        primary.run_paper_final_analysis(root)
        nested.run(root)
        sensitivity.run(root)
        repeated.run(root)
        shapley.run(root)
        aspect.run_aspect_codebook_analysis(root)
        return 0

    raise AssertionError(args.phase)


if __name__ == "__main__":
    raise SystemExit(main())
