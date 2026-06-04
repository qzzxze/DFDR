import argparse
import os
import json
import sys

# Add project root and src/ to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for path in [PROJECT_ROOT, SRC_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rlclean.pipeline.validation.comprehensive_audit import ComprehensiveDatasetAudit


def main():
    parser = argparse.ArgumentParser(description="Comprehensive Audit for Offline RL Cleaned Datasets")
    parser.add_argument("--clean", type=str, required=True, help="Path to the original clean dataset (Ground Truth)")
    parser.add_argument("--noisy", type=str, required=True, help="Path to the original noisy dataset")
    parser.add_argument("--cleaned", type=str, required=True, help="Path to the repaired/cleaned dataset")
    parser.add_argument("--output", type=str, default="outputs/audit_reports", help="Directory to save the audit report")

    args = parser.parse_args()

    if not os.path.exists(args.clean):
        print(f"Error: Clean dataset not found at {args.clean}")
        return
    if not os.path.exists(args.noisy):
        print(f"Error: Noisy dataset not found at {args.noisy}")
        return
    if not os.path.exists(args.cleaned):
        print(f"Error: Cleaned dataset not found at {args.cleaned}")
        return

    print(f"Starting audit...\nClean GT: {args.clean}\nNoisy:    {args.noisy}\nCleaned:  {args.cleaned}\n")
    audit = ComprehensiveDatasetAudit(
        clean_path=args.clean,
        noisy_path=args.noisy,
        cleaned_path=args.cleaned,
    )

    report = audit.run_audit()
    audit.print_report(report)

    os.makedirs(args.output, exist_ok=True)
    dataset_name = os.path.basename(args.cleaned).replace(".pkl", "")
    report_path = os.path.join(args.output, f"audit_report_{dataset_name}.json")

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
