#!/usr/bin/env bash
# ============================================================
# Batch test ablation checkpoints and summarize results to Excel
#
# 适用于当前训练保存结构：
#   checkpoints_ablation_xx/Pavia×4/A1_global_only/seed_123/run_1/LocalOpNet_AELF_global_sam/best.pth
#   checkpoints_ablation_xx/Pavia×4/A1_global_only/seed_123/run_2/LocalOpNet_AELF_global_sam/best.pth
#   ...
#
# 运行：
#   chmod +x run_test_ablation_repeat4_to_excel.sh
#   nohup bash run_test_ablation_repeat4_to_excel.sh > batch_test_repeat4_master.log 2>&1 &
#
# 查看：
#   tail -f batch_test_repeat4_master.log
#
# 输出：
#   ${RESULT_ROOT}/ablation_raw_results.csv
#   ${RESULT_ROOT}/ablation_summary.csv
#   ${RESULT_ROOT}/ablation_results.xlsx
# ============================================================

set -e
set -o pipefail

export PYTHONUNBUFFERED=1

# -----------------------------
# Basic settings
# -----------------------------
export GPU_ID=${GPU_ID:-0}
export CUDA_VISIBLE_DEVICES=${GPU_ID}

# 工程根目录
# 默认使用当前运行脚本所在目录，也可以运行时手动指定：
# PROJECT_DIR=/vol/lh/HSMS/Localop_V10 bash run_test_ablation_repeat4_to_excel.sh
export PROJECT_DIR=${PROJECT_DIR:-$(pwd)}

# -----------------------------
# Folder settings
# 以后只需要改这里即可
# -----------------------------
export CKPT_DIR_NAME=${CKPT_DIR_NAME:-"checkpoints_ablation_06"}
export TEST_DIR_NAME=${TEST_DIR_NAME:-"test_results_ablation_repeat4_06"}

export CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-"${PROJECT_DIR}/${CKPT_DIR_NAME}"}
export RESULT_ROOT=${RESULT_ROOT:-"${PROJECT_DIR}/${TEST_DIR_NAME}"}

# -----------------------------
# Dataset settings
# -----------------------------
export DATA_ROOT=${DATA_ROOT:-"/vol/lh/HSMS/Datasets"}
export DATASET=${DATASET:-"Pavia"}
export SCALE_RATIO=${SCALE_RATIO:-4}
export N_SELECT_BANDS=${N_SELECT_BANDS:-4}

# -----------------------------
# Model / test settings
# -----------------------------
export IMAGE_SIZE=${IMAGE_SIZE:-128}
export N_FEATS=${N_FEATS:-64}
export NUM_BASIS=${NUM_BASIS:-8}

# 是否测试 bicubic only baseline
export RUN_BICUBIC=${RUN_BICUBIC:-1}

mkdir -p "${RESULT_ROOT}/logs"

echo "============================================================"
echo "[Batch Test Start]"
echo "Project dir     : ${PROJECT_DIR}"
echo "Checkpoint root : ${CHECKPOINT_ROOT}"
echo "Result root     : ${RESULT_ROOT}"
echo "GPU             : ${GPU_ID}"
echo "Dataset         : ${DATASET}"
echo "Scale ratio     : ${SCALE_RATIO}"
echo "Start time      : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

cd "${PROJECT_DIR}"

python - <<'PY'
import os
import re
import csv
import math
import time
import zipfile
import shutil
import subprocess
import xml.sax.saxutils as saxutils
from pathlib import Path
from statistics import mean, stdev

# ============================================================
# Paths
# 这里不再写死 checkpoints_ablation_xx / test_results_xx
# 统一从 Bash 开头 export 的环境变量读取
# ============================================================
checkpoint_root = Path(os.environ["CHECKPOINT_ROOT"]).resolve()
result_root = Path(os.environ["RESULT_ROOT"]).resolve()
log_root = result_root / "logs"
log_root.mkdir(parents=True, exist_ok=True)

project_dir = Path(os.environ["PROJECT_DIR"]).resolve()

data_root = os.environ["DATA_ROOT"]
dataset = os.environ["DATASET"]
scale_ratio = int(os.environ["SCALE_RATIO"])
n_select_bands = int(os.environ["N_SELECT_BANDS"])
image_size = int(os.environ["IMAGE_SIZE"])
n_feats = int(os.environ["N_FEATS"])
num_basis = int(os.environ["NUM_BASIS"])
run_bicubic = int(os.environ["RUN_BICUBIC"]) == 1

print("[Python Config]")
print("Project dir     :", project_dir)
print("Checkpoint root :", checkpoint_root)
print("Result root     :", result_root)
print("Log root        :", log_root)

# ============================================================
# Seeds and repeated runs
# 与训练 sh 保持一致
# ============================================================
seeds = [123, 456, 789]
run_ids = [1, 2, 3, 4]

experiments = [
    {
        "method": "A1_global_only",
        "exp_dir": "A1_global_only",
        "model_variant": "global",
        "use_global_delta": 0,
        "purpose": "global > bicubic: HR-MSI spectral guidance is useful",
    },
    {
        "method": "A2_local_only",
        "exp_dir": "A2_local_only",
        "model_variant": "local",
        "use_global_delta": 0,
        "purpose": "local > global: spatially adaptive local spectral mapping is stronger",
    },
    {
        "method": "A3_local_global_delta",
        "exp_dir": "A3_local_global_delta",
        "model_variant": "local",
        "use_global_delta": 1,
        "purpose": "local + global_delta > local only: global prior stabilizes dynamic operator",
    },
    {
        "method": "A4_full",
        "exp_dir": "A4_full",
        "model_variant": "full",
        "use_global_delta": 1,
        "purpose": "full > local: refine head restores residual details",
    },
    {
        "method": "A5_full_without_global_delta",
        "exp_dir": "A5_full_without_global_delta",
        "model_variant": "full",
        "use_global_delta": 0,
        "purpose": "A4 vs A5: verify whether global delta improves the full model",
    },
]

metric_names = [
    "RMSE",
    "PSNR",
    "ERGAS",
    "CC",
    "SAM",
    "SSIM",
    "UIQI",
    "sam_avg",
    "test_time_s",
]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def find_latest_best_ckpt(exp_dir, seed, run_id):
    """
    查找当前训练 sh 对应的保存结构：

        CHECKPOINT_ROOT/{DATASET}×{SCALE_RATIO}/{exp_dir}/seed_{seed}/run_{run_id}/**/best.pth

    例如：

        checkpoints_ablation_05/Pavia×4/A1_global_only/seed_123/run_1/LocalOpNet_AELF_global_sam/best.pth
    """
    base = (
        checkpoint_root
        / f"{dataset}×{scale_ratio}"
        / exp_dir
        / f"seed_{seed}"
        / f"run_{run_id}"
    )

    candidates = list(base.glob("**/best.pth"))

    if not candidates:
        return None

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def parse_test_output(text):
    metrics = {}

    patterns = {
        "RMSE": r"RMSE:\s*([0-9eE+\-.]+)",
        "PSNR": r"PSNR:\s*([0-9eE+\-.]+)",
        "ERGAS": r"ERGAS:\s*([0-9eE+\-.]+)",
        "CC": r"CC:\s*([0-9eE+\-.]+)",
        "SAM": r"SAM:\s*([0-9eE+\-.]+)",
        "SSIM": r"SSIM:\s*([0-9eE+\-.]+)",
        "UIQI": r"UIQI:\s*([0-9eE+\-.]+)",
        "sam_avg": r"sam_avg:\s*([0-9eE+\-.]+)",
        "test_time_s": r"test time\(s\):\s*([0-9eE+\-.]+)",
    }

    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            try:
                metrics[key] = float(m.group(1))
            except ValueError:
                metrics[key] = ""
        else:
            metrics[key] = ""

    return metrics


def run_test(exp, seed, run_id, ckpt):
    log_file = log_root / f"{exp['method']}_seed_{seed}_run_{run_id}_test.log"

    cmd = [
        "python", "test.py",
        "-dataset", dataset,
        "--data_root", data_root,
        "--scale_ratio", str(scale_ratio),
        "--n_select_bands", str(n_select_bands),
        "--pretrained_model_path", str(ckpt),
        "--image_size", str(image_size),
        "--n_feats", str(n_feats),
        "--num_basis", str(num_basis),
        "--model_variant", exp["model_variant"],
        "--use_global_delta", str(exp["use_global_delta"]),
    ]

    print(f"\n[{now()}] Testing {exp['method']} | seed={seed} | run={run_id}")
    print("Checkpoint:", ckpt)
    print("Log:", log_file)

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False
    )

    log_file.write_text(proc.stdout, encoding="utf-8", errors="ignore")

    metrics = parse_test_output(proc.stdout)
    status = "ok" if proc.returncode == 0 else f"failed_returncode_{proc.returncode}"

    row = {
        "method": exp["method"],
        "seed": seed,
        "run_id": run_id,
        "model_variant": exp["model_variant"],
        "use_global_delta": exp["use_global_delta"],
        "checkpoint": str(ckpt),
        "status": status,
        "purpose": exp["purpose"],
        "log_file": str(log_file),
    }

    row.update(metrics)

    if proc.returncode != 0:
        print(f"[Warn] test.py failed for {exp['method']} seed={seed} run={run_id}. See log.")
    else:
        print("[Done]", {k: metrics.get(k, "") for k in ["PSNR", "RMSE", "ERGAS", "SAM"]})

    return row


def run_bicubic_eval():
    """
    Bicubic only baseline：
    不加载网络，直接对 test_lr 做 bicubic 上采样，然后与 test_ref 计算指标。
    该 baseline 是确定性的，只需要跑一次。
    """
    print(f"\n[{now()}] Running bicubic only baseline")

    log_file = log_root / "A0_bicubic_only_test.log"

    code = f'''
import torch
from pathlib import Path

from data_loader import build_datasets
from metrics import calc_psnr, calc_rmse, calc_ergas, calc_sam, calc_cc, calc_ssim, calc_uiqi

dataset = "{dataset}"
data_root = "{data_root}"
scale_ratio = {scale_ratio}
n_select_bands = {n_select_bands}
image_size = {image_size}

root = str(Path(data_root) / dataset)

_, test_list = build_datasets(
    root,
    dataset,
    image_size,
    n_select_bands,
    scale_ratio,
    data_root=data_root
)

test_ref, test_lr, test_hr = test_list

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ref = test_ref.float().to(device)
lr = test_lr.float().to(device)

upsampler = torch.nn.Upsample(
    scale_factor=scale_ratio,
    mode="bicubic",
    align_corners=False
).to(device)

if torch.cuda.is_available():
    torch.cuda.synchronize()

import time
average_times = 10
t0 = time.time()

with torch.no_grad():
    for _ in range(average_times):
        out = upsampler(lr)

if torch.cuda.is_available():
    torch.cuda.synchronize()

t1 = time.time()

ref_np = ref.detach().cpu().numpy()
out_np = out.detach().cpu().numpy()

psnr = calc_psnr(ref_np, out_np)
rmse = calc_rmse(ref_np, out_np)
ergas = calc_ergas(ref_np, out_np, scale_ratio)
sam = calc_sam(ref_np, out_np)
cc = calc_cc(ref_np, out_np)
ssim = calc_ssim(ref_np, out_np)
uiqi = calc_uiqi(ref_np, out_np)

print("Dataset:", dataset)
print("Arch: bicubic_only")
print("average times:", average_times)
print("test time(s):", (t1 - t0) / average_times)
print("RMSE:   {{:.6f}};".format(rmse))
print("PSNR:   {{:.6f}};".format(psnr))
print("ERGAS:  {{:.6f}};".format(ergas))
print("CC:     {{:.6f}};".format(cc))
print("SAM:    {{:.6f}};".format(sam))
print("SSIM:   {{:.6f}};".format(ssim))
print("UIQI:   {{:.6f}};".format(uiqi))
print("sam_avg:   {{:.6f}};".format(sam))
'''

    proc = subprocess.run(
        ["python", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False
    )

    log_file.write_text(proc.stdout, encoding="utf-8", errors="ignore")

    metrics = parse_test_output(proc.stdout)
    status = "ok" if proc.returncode == 0 else f"failed_returncode_{proc.returncode}"

    row = {
        "method": "A0_bicubic_only",
        "seed": "deterministic",
        "run_id": "deterministic",
        "model_variant": "bicubic",
        "use_global_delta": "",
        "checkpoint": "",
        "status": status,
        "purpose": "global > bicubic: verify network and HR-MSI guidance beat interpolation baseline",
        "log_file": str(log_file),
    }

    row.update(metrics)

    if proc.returncode != 0:
        print("[Warn] Bicubic eval failed. See log:", log_file)
    else:
        print("[Done Bicubic]", {k: metrics.get(k, "") for k in ["PSNR", "RMSE", "ERGAS", "SAM"]})

    return row


def safe_mean(values):
    vals = [
        v for v in values
        if isinstance(v, (int, float)) and not math.isnan(v)
    ]
    return mean(vals) if vals else ""


def safe_std(values):
    vals = [
        v for v in values
        if isinstance(v, (int, float)) and not math.isnan(v)
    ]
    return stdev(vals) if len(vals) >= 2 else ""


def make_summary(rows):
    summary_rows = []

    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])

    for method in methods:
        group = [
            r for r in rows
            if r["method"] == method and r.get("status") == "ok"
        ]

        sr = {
            "method": method,
            "n_runs": len(group),
            "purpose": next(
                (r.get("purpose", "") for r in rows if r["method"] == method),
                ""
            )
        }

        for m in metric_names:
            vals = [r.get(m, "") for r in group]
            vals = [v for v in vals if isinstance(v, (int, float))]
            sr[f"{m}_mean"] = safe_mean(vals)
            sr[f"{m}_std"] = safe_std(vals)

        summary_rows.append(sr)

    return summary_rows


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def col_letter(n):
    s = ""
    while n:
        n, rem = divmod(n - 1, 26)
        s = chr(65 + rem) + s
    return s


def cell_xml(value, row_idx, col_idx):
    ref = f"{col_letter(col_idx)}{row_idx}"

    if value is None:
        return f'<c r="{ref}"/>'

    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"><v>{1 if value else 0}</v></c>'

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return f'<c r="{ref}" t="inlineStr"><is><t></t></is></c>'
        return f'<c r="{ref}"><v>{value}</v></c>'

    text = saxutils.escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def sheet_xml(headers, rows):
    max_col = len(headers)
    max_row = len(rows) + 1
    dim = f"A1:{col_letter(max_col)}{max_row}"

    col_widths = []
    for i, h in enumerate(headers, start=1):
        width = 14

        if h in ("checkpoint", "purpose", "log_file"):
            width = 42
        elif h in ("method", "model_variant", "status"):
            width = 22

        col_widths.append(
            f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>'
        )

    xml = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
        f'<dimension ref="{dim}"/>',
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>',
        '<cols>',
        *col_widths,
        '</cols>',
        '<sheetData>',
    ]

    xml.append('<row r="1">')
    for c, h in enumerate(headers, start=1):
        ref = f"{col_letter(c)}1"
        xml.append(
            f'<c r="{ref}" s="1" t="inlineStr"><is><t>{saxutils.escape(str(h))}</t></is></c>'
        )
    xml.append('</row>')

    for r_idx, r in enumerate(rows, start=2):
        xml.append(f'<row r="{r_idx}">')

        for c_idx, h in enumerate(headers, start=1):
            xml.append(cell_xml(r.get(h, ""), r_idx, c_idx))

        xml.append('</row>')

    xml.extend([
        '</sheetData>',
        f'<autoFilter ref="A1:{col_letter(max_col)}{max_row}"/>',
        '</worksheet>'
    ])

    return "\n".join(xml)


def write_xlsx(path, sheets):
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = Path(str(path) + ".tmp")

    if tmp.exists():
        tmp.unlink()

    content_types = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    content_types += '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
    content_types += '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
    content_types += '<Default Extension="xml" ContentType="application/xml"/>\n'
    content_types += '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>\n'
    content_types += '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>\n'

    for i in range(1, len(sheets) + 1):
        content_types += f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>\n'

    content_types += '</Types>'

    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>\n'
        '</Relationships>'
    )

    wb_rels_parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    ]

    for i in range(1, len(sheets) + 1):
        wb_rels_parts.append(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        )

    wb_rels_parts.append(
        f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    wb_rels_parts.append('</Relationships>')

    wb_rels = "\n".join(wb_rels_parts)

    workbook_parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
        '<sheets>'
    ]

    for i, (name, _, _) in enumerate(sheets, start=1):
        workbook_parts.append(
            f'<sheet name="{saxutils.escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
        )

    workbook_parts.append('</sheets></workbook>')
    workbook_xml = "\n".join(workbook_parts)

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/><bgColor indexed="64"/></patternFill></fill>'
        '</fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        '</styleSheet>'
    )

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("xl/workbook.xml", workbook_xml)
        z.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        z.writestr("xl/styles.xml", styles_xml)

        for i, (name, headers, rows) in enumerate(sheets, start=1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(headers, rows))

    shutil.move(tmp, path)


# ============================================================
# Main
# ============================================================
rows = []

if run_bicubic:
    rows.append(run_bicubic_eval())

for exp in experiments:
    for seed in seeds:
        for run_id in run_ids:
            ckpt = find_latest_best_ckpt(exp["exp_dir"], seed, run_id)

            if ckpt is None:
                missing_dir = (
                    checkpoint_root
                    / f"{dataset}×{scale_ratio}"
                    / exp["exp_dir"]
                    / f"seed_{seed}"
                    / f"run_{run_id}"
                )

                print(f"[Warn] Missing checkpoint: {missing_dir}")

                row = {
                    "method": exp["method"],
                    "seed": seed,
                    "run_id": run_id,
                    "model_variant": exp["model_variant"],
                    "use_global_delta": exp["use_global_delta"],
                    "checkpoint": "",
                    "status": "missing_checkpoint",
                    "purpose": exp["purpose"],
                    "log_file": "",
                }

                for m in metric_names:
                    row[m] = ""

                rows.append(row)
                continue

            rows.append(run_test(exp, seed, run_id, ckpt))

summary_rows = make_summary(rows)

raw_fields = [
    "method",
    "seed",
    "run_id",
    "model_variant",
    "use_global_delta",
    "status",
    "checkpoint",
    "purpose",
    "log_file",
] + metric_names

summary_fields = [
    "method",
    "n_runs",
    "purpose",
]

for m in metric_names:
    summary_fields.extend([f"{m}_mean", f"{m}_std"])

raw_csv = result_root / "ablation_raw_results.csv"
summary_csv = result_root / "ablation_summary.csv"
xlsx_path = result_root / "ablation_results.xlsx"

write_csv(raw_csv, rows, raw_fields)
write_csv(summary_csv, summary_rows, summary_fields)

write_xlsx(
    xlsx_path,
    [
        ("RawResults", raw_fields, rows),
        ("Summary", summary_fields, summary_rows),
    ]
)

print("\n============================================================")
print("[All Done]")
print("Raw CSV     :", raw_csv)
print("Summary CSV :", summary_csv)
print("Excel XLSX  :", xlsx_path)
print("============================================================")
PY

echo "============================================================"
echo "[Batch Test Finished]"
echo "Finish time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Result root: ${RESULT_ROOT}"
echo "============================================================"