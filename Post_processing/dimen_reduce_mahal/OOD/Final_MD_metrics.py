import argparse
import os
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import numpy as np

import utils


RUN_STEM_RE = re.compile(r'^(ID|OD)_(.+?)_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$')


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Load fold-level ID/OD CSV files, group them by run token or method, '
            'concatenate ID scores across folds, average OD scores across folds by case, '
            'exclude the top percentile of large scores within each set, and compute '
            'AUROC, AUPRC, and FPR95 for each group.'
        )
    )
    parser.add_argument(
        '--ood-root',
        type=Path,
        required=True,
        help='Root OOD directory that contains Fold1/Fold2/Fold3.',
    )
    parser.add_argument(
        '--folds',
        nargs='+',
        default=['Fold1', 'Fold2', 'Fold3'],
        help='Fold directories to use. Defaults to Fold1 Fold2 Fold3.',
    )
    parser.add_argument(
        '--id-prefix',
        default='ID*.csv',
        help='Glob pattern for ID files inside each fold. Defaults to ID*.csv.',
    )
    parser.add_argument(
        '--od-prefix',
        default='OD*.csv',
        help='Glob pattern for OD files inside each fold. Defaults to OD*.csv.',
    )
    parser.add_argument(
        '--run-filter',
        default=None,
        help='Optional substring that must appear in the shared run token, for example pca_30.',
    )
    parser.add_argument(
        '--group-by',
        choices=['run-token', 'method'],
        default='run-token',
        help='Use method to combine folds whose automatically selected PCA dimensions differ.',
    )
    parser.add_argument(
        '--case-col',
        default='ID',
        help='Case identifier column used to align OD scores before averaging.',
    )
    parser.add_argument(
        '--selection',
        choices=['latest', 'all'],
        default='latest',
        help='Use the latest matching pair per group within each fold, or all matches. Defaults to latest.',
    )
    parser.add_argument(
        '--score-col',
        default='MD',
        help='Score column to use when present. Defaults to MD.',
    )
    parser.add_argument(
        '--percentile',
        type=float,
        default=0.9,
        help='Percentile cutoff to keep at or below, expressed from 0 to 1. Defaults to 0.9.',
    )
    parser.add_argument(
        '--out-csv',
        type=Path,
        default=None,
        help='Optional CSV path for the final metrics across all run tokens.',
    )
    parser.add_argument(
        '--save-aggregated-dir',
        type=Path,
        default=None,
        help='Optional directory to save the final filtered dfin and dfout for each run token.',
    )
    parser.add_argument(
        '--save-roc-dir',
        type=Path,
        default=None,
        help='Optional directory to save ROC/PR figures for each run token.',
    )
    return parser.parse_args()


def parse_run_info(path: Path):
    match = RUN_STEM_RE.match(path.stem)
    if not match:
        return None
    kind, run_token, timestamp = match.groups()
    return {
        'kind': kind,
        'run_token': run_token,
        'timestamp': timestamp,
        'path': path,
    }


def numeric_score_columns(df: pd.DataFrame, preferred: str):
    if preferred in df.columns:
        return [preferred]
    numeric_cols = list(df.select_dtypes(include='number').columns)
    if not numeric_cols:
        raise ValueError(f'No numeric columns found in columns={list(df.columns)}')
    return numeric_cols


def load_id_scores(path: Path, score_col: str):
    df = pd.read_csv(path)
    score_cols = numeric_score_columns(df, score_col)
    if len(score_cols) != 1:
        raise ValueError(
            f'Expected exactly one numeric score column in ID file {path}, found {score_cols}'
        )
    scores = pd.to_numeric(df[score_cols[0]], errors='coerce').reset_index(drop=True)
    if scores.isna().all():
        raise ValueError(f'No valid numeric scores found in ID file {path}')
    return scores


def load_od_scores(path: Path, score_col: str, case_col: str = 'ID'):
    df = pd.read_csv(path, dtype={case_col: 'string'})
    if case_col not in df.columns or df[case_col].isna().any():
        raise ValueError(f'OD file {path} must contain non-missing case identifiers in {case_col}')
    case_ids = df[case_col].str.strip().map(
        lambda value: (value.lstrip('0') or '0') if value.isdecimal() else value
    )
    if case_ids.eq('').any() or case_ids.duplicated().any():
        raise ValueError(f'OD file {path} contains empty or duplicate case identifiers')
    score_cols = numeric_score_columns(df, score_col)
    if len(score_cols) != 1:
        raise ValueError(f'Expected one OD score per case in {path}, found {score_cols}')
    scores = pd.to_numeric(df[score_cols[0]], errors='coerce')
    if scores.empty or not np.isfinite(scores).all():
        raise ValueError(f'OD file {path} contains missing or non-finite scores')
    scores.index = pd.Index(case_ids, name=case_col)
    return scores


def discover_pairs(fold_dir: Path, id_glob: str, od_glob: str, run_filter: str | None):
    id_candidates = defaultdict(list)
    for path in sorted(fold_dir.glob(id_glob)):
        info = parse_run_info(path)
        if not info:
            continue
        if run_filter and run_filter not in info['run_token']:
            continue
        id_candidates[info['run_token']].append(info)

    od_candidates = defaultdict(list)
    for path in sorted(fold_dir.glob(od_glob)):
        info = parse_run_info(path)
        if not info:
            continue
        if run_filter and run_filter not in info['run_token']:
            continue
        od_candidates[info['run_token']].append(info)

    pairs_by_token = defaultdict(list)
    shared_tokens = sorted(set(id_candidates) & set(od_candidates))
    for run_token in shared_tokens:
        id_by_timestamp = {item['timestamp']: item for item in id_candidates[run_token]}
        od_by_timestamp = {item['timestamp']: item for item in od_candidates[run_token]}
        shared_timestamps = sorted(set(id_by_timestamp) & set(od_by_timestamp))
        for timestamp in shared_timestamps:
            pairs_by_token[run_token].append(
                {
                    'run_token': run_token,
                    'timestamp': timestamp,
                    'id_path': id_by_timestamp[timestamp]['path'],
                    'od_path': od_by_timestamp[timestamp]['path'],
                }
            )
    return pairs_by_token


def select_pairs(available_pairs, selection: str):
    if not available_pairs:
        return []
    if selection == 'all':
        return available_pairs
    latest = max(available_pairs, key=lambda item: item['timestamp'])
    return [latest]


def concatenate_id_across_pairs(pairs, score_col: str):
    parts = []
    for pair in pairs:
        parts.append(pd.DataFrame({score_col: load_id_scores(pair['id_path'], score_col)}))
    return pd.concat(parts, ignore_index=True)


def average_od_across_pairs(pairs, score_col: str, case_col: str = 'ID'):
    series_list = []
    for pair in pairs:
        scores = load_od_scores(pair['od_path'], score_col, case_col)
        if series_list and set(scores.index) != set(series_list[0].index):
            raise ValueError(f'OD case identifiers do not match across folds: {pair["od_path"]}')
        series_list.append(scores)

    stacked = pd.concat(series_list, axis=1)
    averaged = stacked.mean(axis=1).rename(score_col).reset_index()
    return averaged


def grouping_token(run_token: str, group_by: str):
    if group_by == 'method':
        return re.sub(r'(^|_)pca_\d+(?=_|$)', r'\1pca_auto', run_token)
    return run_token


def collect_selected_pairs(args):
    selected = defaultdict(list)
    for fold in args.folds:
        fold_dir = args.ood_root / fold
        if not fold_dir.is_dir():
            raise FileNotFoundError(f'Fold directory not found: {fold_dir}')
        pairs_by_token = discover_pairs(fold_dir, args.id_prefix, args.od_prefix, args.run_filter)
        if not pairs_by_token:
            raise ValueError(f'No matching ID/OD pairs found in {fold_dir}')
        fold_groups = defaultdict(list)
        for run_token, pairs in pairs_by_token.items():
            fold_groups[grouping_token(run_token, args.group_by)].extend(pairs)
        for token, pairs in fold_groups.items():
            selected[token].extend(dict(pair, fold=fold) for pair in select_pairs(pairs, args.selection))

    for token, pairs in selected.items():
        missing = set(args.folds) - {pair['fold'] for pair in pairs}
        if missing:
            raise ValueError(f'Group {token} is missing folds {sorted(missing)}; check --group-by and input files')
    return selected


def filter_by_percentile(df: pd.DataFrame, score_col: str, percentile: float):
    if not 0 < percentile <= 1:
        raise ValueError(f'Percentile must be in (0, 1], got {percentile}')
    threshold = df[score_col].quantile(percentile)
    filtered = df[df[score_col] <= threshold].reset_index(drop=True)
    if filtered.empty:
        raise ValueError(
            f'No rows remained after excluding scores above the {percentile:.0%} threshold for {score_col}'
        )
    return filtered, threshold


def safe_token(name: str):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', name)


def extract_pca_tag(run_token: str):
    match = re.search(r'(pca_\d+)', run_token)
    if match:
        return match.group(1)
    return safe_token(run_token)


def main():
    args = parse_args()

    roc_dir = None
    if args.save_roc_dir is not None:
        roc_dir = args.save_roc_dir
    elif args.save_aggregated_dir is not None:
        roc_dir = args.save_aggregated_dir / 'roc_curves'

    if roc_dir is not None:
        roc_dir.mkdir(parents=True, exist_ok=True)

    selected_pairs_by_token = collect_selected_pairs(args)

    if not selected_pairs_by_token:
        raise ValueError('No run tokens were selected for analysis.')

    metrics_rows = []

    for run_token in sorted(selected_pairs_by_token):
        selected_pairs = selected_pairs_by_token[run_token]
        df_in_concat = concatenate_id_across_pairs(selected_pairs, args.score_col)
        df_out_avg = average_od_across_pairs(selected_pairs, args.score_col, args.case_col)

        df_in_filtered, dfin_threshold = filter_by_percentile(
            df_in_concat, args.score_col, args.percentile
        )
        df_out_filtered, dfout_threshold = filter_by_percentile(
            df_out_avg, args.score_col, args.percentile
        )

        auroc, auprc, fpr95 = utils.evaluate(
            df_in_filtered[args.score_col], df_out_filtered[args.score_col]
        )

        if roc_dir is not None:
            utils.plot_roc_pr(
                df_in_filtered[args.score_col],
                df_out_filtered[args.score_col],
                save_dir=str(roc_dir),
                filename_prefix=f'roc_pr_{safe_token(run_token)}_p{int(args.percentile*100)}_{args.selection}',
                show_plot=False,
                separate_files=True,
            )

        metrics_rows.append(
            {
                'run_token': run_token,
                'AUROC': auroc,
                'AUPRC': auprc,
                'FPR95': fpr95,
                'num_id_cases': len(df_in_filtered),
                'num_od_scores': len(df_out_filtered),
                'num_pairs': len(selected_pairs),
                'num_folds': len({pair['fold'] for pair in selected_pairs}),
                'group_by': args.group_by,
                'selection': args.selection,
                'run_filter': args.run_filter or '',
                'percentile': args.percentile,
                'dfin_threshold': dfin_threshold,
                'dfout_threshold': dfout_threshold,
            }
        )

        print(f'Run token: {run_token}')
        for pair in selected_pairs:
            print(f"- {pair['id_path']}")
            print(f"  {pair['od_path']}")
        print()

        if args.save_aggregated_dir:
            args.save_aggregated_dir.mkdir(parents=True, exist_ok=True)
            pca_tag = safe_token(run_token)
            df_in_filtered.to_csv(
                args.save_aggregated_dir / f'{pca_tag}_df_in_concatenated_below_p{int(args.percentile*100)}.csv',
                index=False,
            )
            df_out_filtered.to_csv(
                args.save_aggregated_dir / f'{pca_tag}_df_out_averaged_below_p{int(args.percentile*100)}.csv',
                index=False,
            )

    metrics_df = pd.DataFrame(metrics_rows).sort_values('run_token').reset_index(drop=True)
    print(metrics_df.to_string(index=False))

    
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(args.out_csv, index=False)
    elif args.save_aggregated_dir is not None:
        out_filename = os.path.join(args.save_aggregated_dir, f'metrics_p{int(args.percentile*100)}.csv')
        metrics_df.to_csv(out_filename, index=False)


if __name__ == '__main__':
    main()

