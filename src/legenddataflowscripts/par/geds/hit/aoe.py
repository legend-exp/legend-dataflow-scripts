from __future__ import annotations

import argparse
import copy
import inspect
import logging
import pickle as pkl
import re
import time
import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np
from dbetto.catalog import Props
from pygama.pargen.AoE_cal import *
from pygama.pargen.AoE_cal import CalAoE
from pygama.pargen.utils import load_data

from ....utils import (
    build_log,
    check_pulser_mask,
    convert_dict_np_to_float,
    expand_filelist,
    fill_plot_dict,
    get_pulser_mask,
    map_in_processes,
    prepare_output_paths,
    require_config_keys,
    require_unique_suffixes,
)

mpl.use("agg")  # no display needed; avoids X11 when DISPLAY is set

log = logging.getLogger(__name__)

warnings.filterwarnings(action="ignore", category=RuntimeWarning)


def get_results_dict(aoe_class):
    """Extract serialisable results from a calibrated :class:`~pygama.pargen.AoE_cal.CalAoE` object.

    Parameters
    ----------
    aoe_class : pygama.pargen.AoE_cal.CalAoE
        Calibrated A/E object after calling :meth:`~pygama.pargen.AoE_cal.CalAoE.calibrate`.

    Returns
    -------
    dict
        Mapping of run timestamp → results dictionary.  Each entry contains
        the calibration energy parameter, drift-time parameter, correction
        fit results, low-side and two-sided survival fractions (both overall
        and per-run), and the A/E cut values.
    """
    result_dict = {}
    for tstamp in aoe_class.low_side_sfs_by_run:
        result_dict[tstamp] = {
            "cal_energy_param": aoe_class.cal_energy_param,
            "dt_param": aoe_class.dt_param,
            "rt_correction": aoe_class.dt_corr,
            "1000-1300keV": aoe_class.timecorr_df.to_dict("index"),
            "correction_fit_results": aoe_class.energy_corr_res_dict,
            "low_cut": aoe_class.low_cut_val,
            "high_cut": aoe_class.high_cut_val,
            "low_side_sfs": aoe_class.low_side_sfs.to_dict("index"),
            "2_side_sfs": aoe_class.two_side_sfs.to_dict("index"),
            "low_side_sfs_by_run": aoe_class.low_side_sfs_by_run[tstamp].to_dict(
                "index"
            ),
            "2_side_sfs_by_run": aoe_class.two_side_sfs_by_run[tstamp].to_dict("index"),
        }
    return result_dict


def run_aoe_calibration(
    data,
    cal_dicts,
    results_dicts,
    object_dicts,
    plot_dicts,
    config,
    debug_mode=False,
    override_dict=None,
    n_processes=1,
):
    """Run the A/E calibration and update all output dictionaries.

    Instantiates :class:`~pygama.pargen.AoE_cal.CalAoE` and calls
    :meth:`~pygama.pargen.AoE_cal.CalAoE.calibrate` on *data*.  All input
    mapping arguments are keyed by run timestamp and the corresponding output
    mappings are returned with the A/E results merged in.

    Parameters
    ----------
    data : pandas.DataFrame
        Event-level data containing the energy, current-amplitude, and
        drift-time parameters required by the A/E calibration.
    cal_dicts : dict
        ``{timestamp: operations_dict}`` mapping of existing hit-level
        calibration operations.  Updated in-place with the A/E cut
        expressions.
    results_dicts : dict
        ``{timestamp: results_dict}`` mapping of calibration results from
        preceding steps (energy calibration, partition calibration).
    object_dicts : dict
        ``{timestamp: object_dict}`` mapping of pickled calibration objects
        from preceding steps.
    plot_dicts : dict
        ``{timestamp: plot_dict}`` mapping of existing plot dictionaries.
    config : dict or str or list
        A/E calibration configuration.  Must contain ``run_aoe`` (bool),
        ``cal_energy_param``, ``cut_field``, and ``params`` — a mapping of
        ``{name: param_config}`` with one entry per A/E parameter to
        calibrate.  Each *param_config* must contain ``current_param`` and
        ``energy_param``; optional keys are ``dt_param``, ``dt_corr``,
        ``dep_correct``, ``dt_cut``, ``pdf``, ``mean_func``, ``sigma_func``,
        ``high_cut_val``, ``suffix`` (appended to the output parameter names
        so entries don't collide), and ``plot_options``.  Optional top-level
        key ``use_log_pdf`` (bool, default false): build the unbinned A/E
        and survival-fraction fits from the models' log-densities (iminuit
        ``log=True``) — substantially faster, results differ at
        machine-precision level; requires a pygama version with
        ``use_log_pdf`` support (silently ignored otherwise).
    debug_mode : bool
        Activates additional diagnostic output in :class:`~pygama.pargen.AoE_cal.CalAoE`.
        Defaults to ``False``.
    override_dict : dict, optional
        Per-detector override parameters passed to
        :meth:`~pygama.pargen.AoE_cal.CalAoE.calibrate`.  With suffixed
        ``params`` entries the override keys must use the suffixed names.
    n_processes : int
        Number of ``params`` entries calibrated in parallel, each in its own
        process (default 1: one after the other). Each entry starts from the
        operations in *cal_dicts*, without those added by the other entries.

    Returns
    -------
    cal_dicts : dict
        Updated calibration operations mappings.
    out_result_dicts : dict
        Updated results mappings; A/E results are nested per ``params``
        entry under the ``aoe`` key.
    out_object_dicts : dict
        Updated object mappings including one ``CalAoE`` instance per
        ``params`` entry.
    out_plot_dicts : dict
        Updated plot mappings including A/E diagnostic figures per
        ``params`` entry.
    """
    if isinstance(config, str | list):
        config = Props.read_from(config)

    if config.get("run_aoe", True) is True:
        require_config_keys(
            config,
            ["cal_energy_param", "cut_field", "params"],
            "aoe calibration config",
        )
        require_unique_suffixes(config["params"], "aoe calibration config")
        aoe_objs = {}
        aoe_plot_dict = {}
        out_dicts = {}
        try:
            eres = copy.deepcopy(
                results_dicts[next(iter(results_dicts))]["partition_ecal"][
                    config["cal_energy_param"]
                ]["eres_linear"]
            )

            def eres_func(x):
                return eval(eres["expression"], dict(x=x, **eres["parameters"]))

            if np.isnan(eres_func(2000)):
                raise RuntimeError
        except (KeyError, RuntimeError):
            try:
                eres = copy.deepcopy(
                    results_dicts[next(iter(results_dicts))]["ecal"][
                        config["cal_energy_param"]
                    ]["eres_linear"]
                )

                def eres_func(x):
                    return eval(eres["expression"], dict(x=x, **eres["parameters"]))

            except KeyError:

                def eres_func(x):
                    return x * np.nan

        # opt-in: build the unbinned A/E and survival-fraction fits from the
        # models' log-densities (iminuit log=True mode) — faster, results
        # differ at machine-precision level. Needs a pygama version with
        # use_log_pdf support; fall back silently on older versions.
        use_log_pdf = config.get("use_log_pdf", False)
        if use_log_pdf and "use_log_pdf" not in inspect.signature(CalAoE).parameters:
            log.warning("installed pygama does not support use_log_pdf, ignoring")
            use_log_pdf = False

        def calibrate(entry):
            """Calibrate one A/E parameter, on its own copy of the operations."""
            name, param_config = entry
            task_cal_dicts = copy.deepcopy(cal_dicts)
            require_config_keys(
                param_config,
                ["current_param", "energy_param"],
                f"aoe calibration config params entry '{name}'",
            )
            if "plot_options" in param_config:
                for field, item in param_config["plot_options"].items():
                    param_config["plot_options"][field]["function"] = eval(
                        item["function"]
                    )

            if "dt_cut" in param_config and param_config["dt_cut"] is not None:
                cut_dict = param_config["dt_cut"]["cut"]
                for tstamp in task_cal_dicts:
                    task_cal_dicts[tstamp].update(cut_dict)

                exp = cut_dict[next(iter(cut_dict))]["expression"]
                for key in cut_dict[next(iter(cut_dict))]["parameters"]:
                    exp = re.sub(
                        f"(?<![a-zA-Z0-9]){key}(?![a-zA-Z0-9])", f"@{key}", exp
                    )
                data[next(iter(cut_dict))] = data.eval(
                    exp, local_dict=cut_dict[next(iter(cut_dict))]["parameters"]
                )

            suffix = param_config.get("suffix", None)
            initial_param = "AoE_Uncorr" if suffix is None else f"AoE_Uncorr_{suffix}"
            data[initial_param] = (
                data[param_config["current_param"]] / data[param_config["energy_param"]]
            )

            start = time.time()
            msg = f"calibrating A/E for {name}"
            log.info(msg)

            aoe = CalAoE(
                cal_dicts=task_cal_dicts,
                cal_energy_param=config["cal_energy_param"],
                eres_func=eres_func,
                pdf=eval(param_config.get("pdf", "aoe_peak")),
                mean_func=eval(param_config.get("mean_func", "Pol1")),
                sigma_func=eval(param_config.get("sigma_func", "SigmaFit")),
                selection_string=f"{config['cut_field']}&(~is_pulser)",
                dt_corr=param_config.get("dt_corr", False),
                dep_correct=param_config.get("dep_correct", False),
                dt_cut=param_config.get("dt_cut", None),
                dt_param=param_config.get("dt_param", 3),
                high_cut_val=param_config.get("high_cut_val", 3),
                compt_bands_width=param_config.get(
                    "compt_bands_width", config.get("compt_bands_width", 20)
                ),
                debug_mode=debug_mode | config.get("debug_mode", False),
                **({"use_log_pdf": True} if use_log_pdf else {}),
            )
            aoe.update_cal_dicts(
                {
                    initial_param: {
                        "expression": f"{param_config['current_param']}/{param_config['energy_param']}",
                        "parameters": {},
                    }
                }
            )
            aoe.calibrate(
                data,
                initial_param,
                override_dict=override_dict,
                **({} if suffix is None else {"suffix": suffix}),
            )

            msg = f"A/E calibration for {name} completed in {time.time() - start:.2f} seconds"
            log.info(msg)

            aoe_plots = fill_plot_dict(
                aoe, data, param_config.get("plot_options", None)
            )

            aoe.pdf = aoe.pdf.name
            # need to change eres func as can't pickle lambdas
            try:
                aoe.eres_func = results_dicts[next(iter(results_dicts))][
                    "partition_ecal"
                ][config["cal_energy_param"]]["eres_linear"]
            except KeyError:
                aoe.eres_func = {}

            # operations added or changed by this parameter
            new_ops = {
                tstamp: {
                    key: value
                    for key, value in ops.items()
                    if repr(value) != repr(cal_dicts[tstamp].get(key))
                }
                for tstamp, ops in task_cal_dicts.items()
            }
            return new_ops, get_results_dict(aoe), aoe, aoe_plots

        outputs = map_in_processes(calibrate, config["params"].items(), n_processes)
        for name, (new_ops, out_dict, aoe, aoe_plots) in zip(
            config["params"], outputs, strict=True
        ):
            for tstamp, ops in new_ops.items():
                cal_dicts[tstamp].update(ops)
            out_dicts[name] = out_dict
            aoe_objs[name] = aoe
            aoe_plot_dict[name] = aoe_plots
    else:
        out_dicts = {}
        aoe_objs = {}
        aoe_plot_dict = {}

    out_result_dicts = {}
    for tstamp, result_dict in results_dicts.items():
        out_result_dicts[tstamp] = dict(
            **result_dict, aoe={name: d[tstamp] for name, d in out_dicts.items()}
        )

    out_object_dicts = {}
    for tstamp, object_dict in object_dicts.items():
        out_object_dicts[tstamp] = dict(**object_dict, aoe=aoe_objs)

    common_dict = (
        aoe_plot_dict.pop("common") if "common" in list(aoe_plot_dict) else None
    )
    out_plot_dicts = {}
    for tstamp, plot_dict in plot_dicts.items():
        if "common" in list(plot_dict) and common_dict is not None:
            plot_dict["common"].update(common_dict)
        elif common_dict is not None:
            plot_dict["common"] = common_dict
        plot_dict.update({"aoe": aoe_plot_dict})
        out_plot_dicts[tstamp] = plot_dict

    return cal_dicts, out_result_dicts, out_object_dicts, out_plot_dicts


def par_geds_hit_aoe() -> None:
    """Calibrate the A/E (current-amplitude over energy) pulse-shape discriminant.

    CLI entry point registered as ``par-geds-hit-aoe``.  Loads DSP data for a
    single detector channel, applies energy and pulser masks, and runs
    :func:`run_aoe_calibration` to derive the A/E mean, width, and cut
    values as a function of energy and (optionally) drift time.  Results are
    written to *hit-pars* (JSON/YAML) and the calibration object is serialised
    to *aoe-results* (pickle).

    Notes
    -----
    **Command-line arguments**

    ``files`` : list of str
        One or more file lists (``.filelist``) containing DSP LH5 paths.
    ``--pulser-file`` : str, optional
        Path to the pulser mask file.
    ``--tcm-filelist`` : str, optional
        Unused placeholder.
    ``--ecal-file`` : str
        Energy calibration output file (JSON/YAML with ``pars`` and
        ``results`` keys).
    ``--eres-file`` : str
        Energy calibration pickle file containing calibration objects.
    ``--inplots`` : str, optional
        Existing pickle plot file to merge with A/E plots.
    ``--timestamp`` : str
        Run timestamp label (default ``"20000101T000000Z"``).
    ``--log`` : str, optional
        Path to the log file.
    ``--log-config`` : str, optional
        Logging configuration file.
    ``--config-file`` : list of str
        A/E calibration configuration file(s).
    ``--table-name`` : str
        LH5 table path within the DSP files.
    ``--detector`` : str, optional
        Detector name used to look up override parameters.
    ``--override-files`` : list of str, optional
        JSON/YAML file(s) with detector-specific override parameters.
    ``--plot-file`` : str, optional
        Output path for diagnostic plots (pickle).
    ``--hit-pars`` : str
        Output path for the A/E hit parameters (JSON/YAML).
    ``--aoe-results`` : str
        Output path for the serialised A/E calibration object (pickle).
    ``--n-processes`` : int
        Number of A/E parameters calibrated in parallel, each in its own
        process (default 1: one after the other). Each process needs about as
        much memory as the loaded data.
    ``-d`` / ``--debug``
        Enable debug mode for additional diagnostic output.
    """
    argparser = argparse.ArgumentParser()
    argparser.add_argument("files", help="files", nargs="*", type=str)
    argparser.add_argument(
        "--pulser-file", help="pulser_file", type=str, required=False
    )
    argparser.add_argument(
        "--tcm-filelist", help="tcm_filelist", type=str, required=False
    )

    argparser.add_argument("--ecal-file", help="ecal_file", type=str, required=True)
    argparser.add_argument("--eres-file", help="eres_file", type=str, required=True)
    argparser.add_argument("--inplots", help="in_plot_path", type=str, required=False)

    argparser.add_argument(
        "--timestamp",
        help="timestamp",
        type=str,
        required=False,
        default="20000101T000000Z",
    )

    argparser.add_argument("--log", help="log_file", type=str)
    argparser.add_argument(
        "--log-config", help="Log config file", type=str, required=False, default={}
    )

    argparser.add_argument(
        "--config-file", help="Config file", type=str, nargs="*", required=True
    )

    argparser.add_argument("--table-name", help="table name", type=str, required=True)

    argparser.add_argument("--detector", help="detector name", type=str)
    argparser.add_argument(
        "--override-files", help="override files", nargs="*", type=str
    )

    argparser.add_argument("--plot-file", help="plot_file", type=str, required=False)
    argparser.add_argument("--hit-pars", help="hit_pars", type=str)
    argparser.add_argument("--aoe-results", help="aoe_results", type=str)

    argparser.add_argument(
        "--n-processes",
        help="number of A/E parameters calibrated in parallel",
        type=int,
        default=1,
    )
    argparser.add_argument("-d", "--debug", help="debug_mode", action="store_true")
    args = argparser.parse_args()

    log = build_log(args.log_config, args.log)

    prepare_output_paths(args.plot_file, args.hit_pars, args.aoe_results)

    kwarg_dict = Props.read_from(args.config_file)
    require_config_keys(kwarg_dict, ["run_aoe"], f"aoe config ({args.config_file})")

    ecal_dict = Props.read_from(args.ecal_file)
    cal_dict = ecal_dict["pars"]
    eres_dict = ecal_dict["results"]

    with Path(args.eres_file).open("rb") as o:
        object_dict = pkl.load(o)

    if args.inplots:
        with Path(args.inplots).open("rb") as r:
            out_plot_dict = pkl.load(r)
    else:
        out_plot_dict = {}

    files = expand_filelist(args.files)

    if kwarg_dict["run_aoe"] is True:
        require_config_keys(
            kwarg_dict,
            ["cal_energy_param", "cut_field", "threshold", "params"],
            f"aoe config ({args.config_file})",
        )
        params = [
            kwarg_dict["cal_energy_param"],
            kwarg_dict["cut_field"],
            "tp_0_est",
            "tp_99",
            "timestamp",
        ]
        for name, param_config in kwarg_dict["params"].items():
            require_config_keys(
                param_config,
                ["current_param", "energy_param"],
                f"aoe config params entry '{name}' ({args.config_file})",
            )
            params.append(param_config["current_param"])
            params.append(param_config["energy_param"])
            if "dt_param" in param_config:
                params.append(param_config["dt_param"])
            else:
                params.append("dt_eff")
            if "dt_cut" in param_config and param_config["dt_cut"] is not None:
                cal_dict.update(param_config["dt_cut"]["cut"])
                params.append(param_config["dt_cut"]["out_param"])
        params = list(dict.fromkeys(params))
        # load data in
        data, threshold_mask = load_data(
            files,
            args.table_name,
            cal_dict,
            params=params,
            threshold=kwarg_dict["threshold"],
            return_selection_mask=True,
        )
        msg = f"Loaded {len(data)} events"
        log.info(msg)

        if args.pulser_file is not None:
            mask = get_pulser_mask(
                pulser_file=args.pulser_file,
            )
        else:
            mask = np.zeros(len(threshold_mask), dtype=bool)

        check_pulser_mask(mask, threshold_mask, args.table_name)
        data["is_pulser"] = mask[threshold_mask]

        msg = f"{len(data.query('~is_pulser'))}  non pulser events"
        log.info(msg)

        data["run_timestamp"] = args.timestamp

        override_dict = None
        if args.override_files:
            if args.detector is None:
                msg = "--detector is required when --override-files is given"
                raise ValueError(msg)
            override_dict = Props.read_from(args.override_files)
            override_dict = override_dict.get(args.detector, None)

        cal_dict, results_dicts, object_dicts, plot_dicts = run_aoe_calibration(
            data,
            {args.timestamp: cal_dict},
            {args.timestamp: eres_dict},
            {args.timestamp: object_dict},
            {args.timestamp: out_plot_dict},
            kwarg_dict,
            debug_mode=args.debug,
            override_dict=override_dict,
            n_processes=args.n_processes,
        )
        cal_dict = cal_dict[args.timestamp]
        results_dict = results_dicts[args.timestamp]
        aoe = object_dicts[args.timestamp]["aoe"]
        plot_dict = plot_dicts[args.timestamp]
    else:
        aoe = {}
        plot_dict = out_plot_dict
        results_dict = {}
    if args.plot_file:
        with Path(args.plot_file).open("wb") as w:
            pkl.dump(plot_dict, w, protocol=pkl.HIGHEST_PROTOCOL)

    final_hit_dict = {
        "pars": {"operations": cal_dict},
        "results": results_dict,
    }

    final_hit_dict = convert_dict_np_to_float(final_hit_dict)

    Props.write_to(args.hit_pars, final_hit_dict)

    with Path(args.aoe_results).open("wb") as w:
        pkl.dump(dict(**object_dict, aoe=aoe), w, protocol=pkl.HIGHEST_PROTOCOL)
