import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback


DEFAULT_ATLAS_FOLDER = "/path/to/atlas_folder"  # Input your own path for atlas folder
DEFAULT_SUBJECT_FOLDERS = [
    "/path/to/subject_folder_old",  # Input your own path for older subjects directory
    "/path/to/subject_folder_young",  # Input your own path for younger subjects directory
]


def _init_worker(itk_threads):
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(itk_threads)
    import itk  # noqa: F401
    try:
        itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(int(itk_threads))
    except Exception:
        pass


def elastix_pipeline(args_tuple):
    atlas_folder, subject_folder, subject, atlas_id, force_reg, force_coords = args_tuple
    t0 = time.time()
    try:
        from test_run_elastix import Run_elastix
        from Save_transformed_points import Save_transformed_points

        Run_elastix(atlas_folder, subject_folder, subject, atlas_id=atlas_id, force=force_reg)
        Save_transformed_points(subject_folder, subject, force=force_coords or force_reg)
        return (subject_folder, subject, "ok", time.time() - t0, "")
    except Exception:
        return (subject_folder, subject, "error", time.time() - t0, traceback.format_exc())


def discover_subjects(subject_folder):
    return sorted(
        filename[:-len("_r1.nii.gz")]
        for filename in os.listdir(subject_folder)
        if filename.endswith("_r1.nii.gz")
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run Elastix atlas registration and generate canonical coordinate matrices."
    )
    parser.add_argument(
        "--atlas-folder",
        default=DEFAULT_ATLAS_FOLDER,
        help="Folder containing <atlas-id>_r1.nii.gz and <atlas-id>_mk.nii.gz.",
    )
    parser.add_argument(
        "--atlas-id",
        default="55",
        help="Atlas subject ID (default: 55).",
    )
    parser.add_argument(
        "--subject-folders",
        nargs="+",
        default=DEFAULT_SUBJECT_FOLDERS,
        help="One or more subject folders containing <id>_r1.nii.gz and <id>_mk.nii.gz.",
    )
    parser.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help="Optional subset of subject IDs to run.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=8,
        help="Number of parallel worker processes (default: 8).",
    )
    parser.add_argument(
        "--itk-threads",
        type=int,
        default=8,
        help="ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS per worker (default: 8).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run both Elastix registration and coordinate generation even if outputs exist.",
    )
    parser.add_argument(
        "--force-coords",
        action="store_true",
        help="Recompute coordinate .npy files even if they already exist.",
    )
    args = parser.parse_args()

    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.itk_threads)
    from shutil import copyfile

    param_src_dir = "/path/to/elastix_param_files"  # Input your own path for Elastix parameter files directory

    tasks = []
    for folder in args.subject_folders:
        elastix_dir = os.path.join(folder, "elastix")
        os.makedirs(elastix_dir, exist_ok=True)
        for fname in ("parameter_file0.txt", "parameter_file1.txt"):
            dst = os.path.join(elastix_dir, fname)
            if not os.path.exists(dst):
                copyfile(os.path.join(param_src_dir, fname), dst)
        os.makedirs(os.path.join(folder, "CoordinateMatrix"), exist_ok=True)
        available = discover_subjects(folder)
        if args.subjects:
            wanted = set(args.subjects)
            selected = [s for s in available if s in wanted]
        else:
            selected = available
        for subj in selected:
            tasks.append((args.atlas_folder, folder, subj, args.atlas_id, args.force, args.force_coords))

    if not tasks:
        print("No matching subjects found.", flush=True)
        sys.exit(1)

    print(
        f"Running Elastix coordinate pipeline for {len(tasks)} subject(s) "
        f"(atlas={args.atlas_folder}/{args.atlas_id}, n_jobs={args.n_jobs}, "
        f"itk_threads={args.itk_threads})",
        flush=True,
    )
    t_start = time.time()

    if args.n_jobs <= 1 or len(tasks) == 1:
        _init_worker(args.itk_threads)
        results = [elastix_pipeline(t) for t in tasks]
        for folder, subj, status, elapsed, err in results:
            if status == "ok":
                print(f"[1/1] OK {os.path.basename(folder)}/{subj} ({elapsed:.1f}s)", flush=True)
            else:
                print(f"[1/1] FAIL {os.path.basename(folder)}/{subj} ({elapsed:.1f}s)\n{err}", flush=True)
    else:
        n_workers = min(args.n_jobs, len(tasks))
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_workers, initializer=_init_worker, initargs=(args.itk_threads,)) as pool:
            results = []
            for res in pool.imap_unordered(elastix_pipeline, tasks):
                results.append(res)
                folder, subj, status, elapsed, err = res
                done_cnt = len(results)
                if status == "ok":
                    print(
                        f"[{done_cnt}/{len(tasks)}] OK {os.path.basename(folder)}/{subj} ({elapsed:.1f}s)",
                        flush=True,
                    )
                else:
                    print(
                        f"[{done_cnt}/{len(tasks)}] FAIL {os.path.basename(folder)}/{subj} ({elapsed:.1f}s)\n{err}",
                        flush=True,
                    )

    failures = [r for r in results if r[2] != "ok"]
    print(
        f"Finished {len(results) - len(failures)}/{len(results)} subjects "
        f"in {(time.time() - t_start) / 60:.2f} min.",
        flush=True,
    )
    if failures:
        print("Failed subjects:", [(os.path.basename(r[0]), r[1]) for r in failures], flush=True)
        for r in failures:
            print(f"--- Error for {r[0]}/{r[1]} ---\n{r[4]}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

