"""Create an E3-completed tracker snapshot, preserving earlier workbooks."""
import argparse
from pathlib import Path

from .e3_pilot import _read_json
from .e3_paths import e3_result_path
from .e3_review import load_rows, verify_manifest


def build_tracker(root, source, destination):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.workbook.properties import CalcProperties

    root = Path(root)
    verify_manifest(root)
    settings = _read_json(root / "selected_settings.json")
    rows = load_rows(e3_result_path(root, "pilot_results.csv"))
    corrected = load_rows(e3_result_path(root, "qat_inference_results.csv"))
    book = load_workbook(source)
    date = settings["completed_at"][:10]
    ptq, qat = settings["ptq"], settings["qat"]
    ptq_text = (f"{ptq['calibration_method']}; {ptq['calibration_size']} training images; "
                f"per-channel S8 weights; U8 activations; reduce_range={ptq['reduce_range']}")
    qat_text = (f"SGD lr={qat['learning_rate']}; 1 extra epoch; batch 16; momentum 0.9; "
                "weight decay 0.0001; constant schedule; reference inference export")
    plan = book["Plan"]
    for row in range(5, plan.max_row + 1):
        experiment = plan.cell(row, 1).value
        if experiment == "E3":
            for column, value in {9: "Done", 10: "2026-11-04", 11: date,
                                  12: "68 original outcomes + 4 inference-only corrective exports; no new training or test evaluations. Settings frozen with explicit degraded conditions. See E3 Pilot Results and ../results/e3/summary.md."}.items():
                plan.cell(row, column, value)
        elif experiment == "E6":
            plan.cell(row, 3, "Independent 1/3/5/10-epoch QAT budget sensitivity/cost study on the two planned pairs, seed 42. The main E5 budget is already frozen at one epoch; do not retune it after test evaluation.")
            plan.cell(row, 12, "ResNet-18/CIFAR-10 and EfficientNet-B0/CIFAR-100; seed 42. E6 follows E5 and does not choose the main E5 epoch budget.")
        elif experiment in ("E7a", "E7b"):
            plan.cell(row, 12, "Use the existing E2 seed-42 checkpoints; settings frozen by E3.")
    decisions = book["Decisions"]
    updates = {11: ptq_text, 12: qat_text,
               13: "ONNX Runtime 1.30.0 CPUExecutionProvider; PTQ U8S8/reduce_range=True; QAT U8S8/full range with reference inference conversion. E9 benchmark details remain separate.",
               17: "Paired final test accuracy drop vs FP32, percentage points",
               18: "Median single-image (batch-1) CPU latency",
               19: "Accuracy recovered (pp) per QAT wall-clock minute; compare QAT cost with PTQ calibration cost"}
    for row, value in updates.items():
        decisions.cell(row, 3, value)
        decisions.cell(row, 4, date)
        decisions.cell(row, 5, "Frozen at E3 completion; results/e3/selected_settings.json")
    if "Remaining Experiments Plan" in book.sheetnames:
        sheet = book["Remaining Experiments Plan"]
        sheet["A2"] = "E0, E1, the 24-run primary pretrained-224 E2 baseline and E3 are complete. E3 settings are frozen with explicit degraded conditions. The native CIFAR-32 scratch comparison remains separate."
        for row in range(6, sheet.max_row + 1):
            phase = sheet.cell(row, 2).value
            if phase in ("E3-0", "E3"):
                sheet.cell(row, 9, f"Done {date}; settings frozen, degraded conditions retained")
                if phase == "E3":
                    sheet.cell(row, 5, "68 original outcomes plus four corrective inference exports using the same trained QAT weights. Zero test evaluations.")
                    sheet.cell(row, 6, "Completed staged PTQ and one-epoch QAT learning-rate screens. Corrected QAT inference conversion folds BN and disables captured training-time stochastic depth. Freeze the measured one-epoch main budget; E6 is a later sensitivity study.")
                    sheet.cell(row, 8, "../results/e3/summary.md; selected_settings.json; records/failure_log.csv; audits/data_manifest.json; completion_manifest.json; E3 Pilot Results tab")
            elif phase in ("E4", "E5-QAT", "E5-control", "E7a", "E7b"):
                sheet.cell(row, 9, "Ready; E3 settings frozen (execution not started)")
            elif phase == "E6":
                sheet.cell(row, 6, "Run independent 1/3/5/10-epoch sensitivity/cost conditions from the same seed-42 E2 checkpoints. Do not retune the main one-epoch E5 budget after final test evaluation.")
                sheet.cell(row, 8, "Budget sensitivity and accuracy-recovery-versus-QAT-time curves; paired validation metrics and cost records.")
                sheet.cell(row, 9, "Blocked by E5; main epoch-budget dependency resolved")
            elif phase == "D3":
                sheet.cell(row, 4, "Primary endpoints frozen at E3 completion: paired accuracy drop (pp), median batch-1 CPU latency, QAT accuracy recovered per minute. CI and multiple-comparison methods remain to be specified before E10.")
                sheet.cell(row, 6, f"Endpoints frozen {date}; analysis details pending")
            elif phase == "D5":
                sheet.cell(row, 4, "Bounded E3 protocol executed; 68 original outcomes plus four preregistered corrective inference exports. Settings, manifests and limitations are frozen.")
                sheet.cell(row, 6, f"Complete {date}")
    checklist = book["Checklist"]
    for row, value in {
        4: "Applied: all four models checked; degraded E1 outcomes retained",
        5: "Applied in E3: validation only; final test evaluation pending E4/E5",
        6: "Applied: converted inference artifacts evaluated; original and corrected QAT outputs retained",
        7: "Pending E9 benchmark protocol/execution",
        8: "Applied: seed-42 E2 inputs hashed in E3 completion manifest",
        9: "Control specified: same one extra epoch, batch 16 and optimizer; execution pending E5",
        10: "Applied in E3: ORT CPU validation; E9 timings pending",
        11: "Applied: original allocation failures logged; corrective exports labelled separately",
    }.items():
        checklist.cell(row, 3, value)
    readme = book["README"]
    readme["B11"] = "E0, E1, primary E2 and E3 complete. E3 settings frozen with degraded conditions; see E3 Pilot Results and results/e3/summary.md. E4/E5 execution has not started."
    for name in ("E3 Pilot Results", "E3 Frozen Settings"):
        if name in book.sheetnames:
            del book[name]
    sheet = book.create_sheet("E3 Frozen Settings")
    for row in [
        ["E3 complete: validation-only settings and limitations"],
        ["Frozen at", settings["completed_at"]],
        ["PTQ", ptq_text], ["QAT", qat_text],
        ["PTQ support", f"{ptq['pairs_passing_both_gates']}/8 pairs pass both gates"],
        ["QAT support", f"{qat['pairs_passing_both_gates']}/2 screened pairs pass both gates"],
        ["Thresholds", "Accuracy loss <=2 pp AND >=90% quantized Conv/Gemm kernels"],
        ["Data", "Fixed 1,000-example validation subset; training-only calibration; no test data"],
        ["E5 control", qat["continued_fp32_control"]],
        ["E6 relationship", qat["epoch_budget_rationale"]],
        ["Failures", "Seven Entropy and seven Percentile allocation failures retained; method selection is resource-dependent"],
        ["Artifacts", "../results/e3/selected_settings.json; summary.md; completion_manifest.json"],
    ]:
        sheet.append(row)
    for caveat in settings["caveats"]:
        sheet.append(["Limitation", caveat])
    sheet.column_dimensions["A"].width = 25
    sheet.column_dimensions["B"].width = 115
    for row in sheet:
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.row_dimensions[row[0].row].height = 45
    sheet = book.create_sheet("E3 Pilot Results")
    sheet.append(["E3 validation outcomes: original pilot and corrective inference exports; these are not test results"])
    sheet.append(["Role", "Run ID", "Dataset", "Architecture", "Seed", "Method", "Calibration N", "Activation", "Reduce range", "QAT LR", "QAT epochs", "QAT batch", "FP32 validation %", "Converted validation %", "Loss pp", "Integer kernels %", "Status", "Artifact", "Notes"])
    for role, outcomes in [("Original pilot", rows), ("Corrected QAT inference", corrected)]:
        for row in outcomes:
            sheet.append([role, row["run_id"], row["dataset"], row["architecture"], row["seed"],
                          row.get("calibration_method"), row.get("calibration_size"),
                          row.get("activation_type"), row.get("reduce_range"),
                          row.get("qat_learning_rate"), row.get("qat_epochs"), row.get("qat_batch_size"),
                          100*row["fp32_validation_accuracy"] if row.get("fp32_validation_accuracy") is not None else None,
                          100*row["validation_accuracy"] if row.get("validation_accuracy") is not None else None,
                          row.get("accuracy_loss_pp"),
                          100*row["ort_quantized_kernel_coverage"] if row.get("ort_quantized_kernel_coverage") is not None else None,
                          row["status"], row.get("artifact_path"), row.get("note")])
    sheet.freeze_panes = "C3"
    sheet.auto_filter.ref = f"A2:S{sheet.max_row}"
    for column in range(1, 20):
        from openpyxl.utils import get_column_letter
        sheet.column_dimensions[get_column_letter(column)].width = 20
    sheet.column_dimensions["B"].width = 70
    sheet.column_dimensions["R"].width = 80
    sheet.column_dimensions["S"].width = 100
    for cell in sheet[2]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="17365D")
    book.calculation = CalcProperties(fullCalcOnLoad=True)
    book.save(destination)
    print(f"Saved E3-completed tracker: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/e3")
    parser.add_argument("--source", default="experiments/quantization_experiment_plan_frozen_thresholds.xlsx")
    parser.add_argument("--destination", default="experiments/quantization_experiment_plan_e3_complete.xlsx")
    args = parser.parse_args()
    build_tracker(args.out_dir, args.source, args.destination)


if __name__ == "__main__":
    main()
