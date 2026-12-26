import os
import subprocess
import sys

script_file_name = 'Final_MD_metrics.py'

args = [
	'--ood-root',
	'/path/to/ood_root',  # Input your own path for OOD root directory
	'--selection',
	'latest',
	'--group-by',
	'method',
	'--percentile',
	'0.95',
	'--save-aggregated-dir',
	'/path/to/ood_aggregated_results',  # Input your own path for aggregated OOD results directory
	'--save-roc-dir',
	'/path/to/roc_curves_output',  # Input your own path for ROC curves output directory
]

script_path = os.path.join(os.path.dirname(__file__), script_file_name)
subprocess.run([sys.executable, script_path, *args], check=True)
