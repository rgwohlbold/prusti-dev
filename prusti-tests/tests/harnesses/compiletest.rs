// © 2020, ETH Zurich
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use prusti_server::{
    save_verification_cache, spawn_server_thread, verification_cache_hits_and_misses,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fmt::Debug,
    fs,
    io::Write,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};
use ui_test::{
    custom_flags::rustfix::RustfixMode,
    default_file_filter, default_per_file_config, run_tests_generic,
    spanned::Spanned,
    status_emitter::{Gha, RevisionStyle, StatusEmitter, Summary, TestStatus},
    test_result::TestResult,
    AbortCheck, Args, Config,
};

/// The test groups, each with `fail`, `pass` and `ui` tests in `prusti-tests/tests/<group>/`, and
/// the environment that Prusti runs them in.
const GROUPS: [(&str, &[(&str, &str)]); 4] = [
    // Test the parsing of specifications. This doesn't run the verifier.
    ("parse", &[("PRUSTI_VERIFY_MODE", "compile-only")]),
    // Test the type-checking of specifications. This doesn't run the verifier.
    ("typecheck", &[("PRUSTI_VERIFY_MODE", "compile-only")]),
    // Test the verifier.
    ("verify", &[("PRUSTI_CHECK_OVERFLOWS", "false")]),
    // Test the verifier with overflow checks enabled.
    ("verify_overflow", &[]),
];

const PCG_TESTS: &str = "pcg/test-files";

static PCG_KNOWN_FAILURES: LazyLock<BTreeSet<PathBuf>> = LazyLock::new(|| {
    fs::read_to_string("prusti-tests/tests/pcg-known-failures.txt")
        .unwrap()
        .lines()
        .map(|name| Path::new(PCG_TESTS).join(name))
        .collect()
});

type TestsResult = ui_test::color_eyre::Result<()>;

/// The stderr of each failing known failure, by path, and `None` for one that passed.
type KnownFailureResults = Arc<Mutex<BTreeMap<PathBuf, Option<Vec<u8>>>>>;

/// Records the results of the known failures, which are run after the other tests.
struct RecordKnownFailures {
    results: KnownFailureResults,
    path: PathBuf,
    revision: String,
}

impl StatusEmitter for RecordKnownFailures {
    fn register_test(&self, path: PathBuf) -> Box<dyn TestStatus> {
        self.for_path(&path)
    }

    fn finalize(&self, _: usize, _: usize, _: usize, _: usize, _: bool) -> Box<dyn Summary> {
        Box::new(())
    }
}

impl TestStatus for RecordKnownFailures {
    fn for_revision(&self, revision: &str, _style: RevisionStyle) -> Box<dyn TestStatus> {
        Box::new(RecordKnownFailures {
            results: self.results.clone(),
            path: self.path.clone(),
            revision: revision.to_string(),
        })
    }

    fn for_path(&self, path: &Path) -> Box<dyn TestStatus> {
        Box::new(RecordKnownFailures {
            results: self.results.clone(),
            path: path.to_path_buf(),
            revision: self.revision.clone(),
        })
    }

    fn failed_test<'a>(&'a self, _: &'a str, _: &'a [u8], _: &'a [u8]) -> Box<dyn Debug + 'a> {
        Box::new(())
    }

    /// A test with revisions is a known failure if one of them fails.
    fn done(&self, result: &TestResult, _aborted: bool) {
        let mut results = self.results.lock().unwrap();
        let entry = results.entry(self.path.clone()).or_default();
        if let Err(errored) = result {
            entry
                .get_or_insert_default()
                .extend_from_slice(&errored.stderr);
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn revision(&self) -> &str {
        &self.revision
    }
}

/// The first errors and notes in `stderr`, which say why a known failure fails.
fn failure_reason(stderr: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(stderr)
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("error") || line.starts_with("= note:"))
        .filter(|line| !line.contains("bug report") && !line.starts_with("error: aborting"))
        .take(3)
        .map(String::from)
        .collect()
}

fn prusti_config(path: String, env: &[(&str, &str)], abort_check: &AbortCheck) -> Config {
    let mut config = Config::rustc(path);
    config.out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/ui");
    config.abort_check = abort_check.clone();
    config.program.program = super::tested_bin("prusti-rustc");
    config.program.args.push("-Awarnings".into());
    config
        .program
        .envs
        .push(("RUSTC_ICE".into(), Some("0".into()))); // suppress rustc-ice*.txt files
    config.program.envs.extend(
        [
            ("PRUSTI_FULL_COMPILATION", "true"),
            ("PRUSTI_QUIET", "true"),
        ]
        .iter()
        .chain(env)
        .map(|(k, v)| (k.into(), Some(v.into()))),
    );
    // `//@ known-failure` marks a test that shows a bug or a missing feature. Such tests are run
    // after the others, see `run`.
    config
        .custom_comments
        .insert("known-failure", |_parser, _args, _span| {});
    config
}

fn per_file_config(config: &mut Config, file_contents: &Spanned<Vec<u8>>) {
    default_per_file_config(config, file_contents);
    // Expected outputs refer to the directory of the test file as `$DIR`. Not
    // `Config::path_filter`, which canonicalizes the path, while the outputs show it relative.
    if let Some(dir) = file_contents.span.file.parent() {
        let dir = ui_test::Match::from(dir);
        let comments = config.comment_defaults.base();
        for normalize in [
            &mut comments.normalize_stderr,
            &mut comments.normalize_stdout,
        ] {
            normalize.push((dir.clone(), b"$DIR".into()));
        }
    }
}

pub(crate) fn run() -> TestsResult {
    // Run from the repository root, so that reported test paths are relative to it.
    env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())?;

    // The server verifies in this process, which does not get the settings that `prusti-rustc`
    // passes to the driver. Without this one, `PRUSTI_USE_SMT_WRAPPER` makes it panic.
    env::set_var(
        "PRUSTI_SMT_SOLVER_WRAPPER_PATH",
        super::tested_bin("prusti-smt-solver"),
    );

    // Spawn server process as child (so it stays around until main function terminates)
    let server_address = spawn_server_thread();
    env::set_var("PRUSTI_SERVER_ADDRESS", server_address.to_string());

    let abort_check = AbortCheck::default();
    let ctrlc_abort_check = abort_check.clone();
    _ = ctrlc::try_set_handler(move || ctrlc_abort_check.abort());

    let args = Args::test()?;
    let mut configs = vec![];
    for (group_name, env) in GROUPS {
        let mut fail = prusti_config(
            format!("prusti-tests/tests/{group_name}/fail"),
            env,
            &abort_check,
        );
        fail.comment_defaults.base().normalize_stderr.push((
            ui_test::Match::Regex(regex::bytes::Regex::new(".*\n").unwrap()),
            b"".into(),
        ));
        let mut pass = prusti_config(
            format!("prusti-tests/tests/{group_name}/pass"),
            env,
            &abort_check,
        );
        pass.comment_defaults.base().exit_status = Spanned::dummy(0).into();
        pass.comment_defaults.base().require_annotations = Spanned::dummy(false).into();
        // A `ui` test checks Prusti's output against its `.stderr` and `.stdout` files, whether
        // or not it reports errors.
        let mut ui = prusti_config(
            format!("prusti-tests/tests/{group_name}/ui"),
            env,
            &abort_check,
        );
        ui.comment_defaults.base().exit_status = Default::default();
        ui.comment_defaults.base().require_annotations = Spanned::dummy(false).into();
        // The suggestions in a `ui` test's output are checked as part of its `.stderr` file, not
        // applied.
        ui.comment_defaults
            .base()
            .set_custom("rustfix", RustfixMode::Disabled);
        // Locations in the sources of the contracts, e.g. of the specification of a panicking
        // function, move whenever the contracts are edited, so the outputs show `LL:COL` in place
        // of their line and column.
        ui.filter(
            r"(prusti-contracts/src/\S+\.rs):[0-9]+:[0-9]+",
            "${1}:LL:COL",
        );
        configs.extend([fail, pass, ui]);
    }
    // The PCG's test programs, run like `verify` tests. Their comments are for the PCG's test
    // harness, so no comments are read as commands (`comment_start` never matches).
    let mut pcg = prusti_config(
        PCG_TESTS.to_string(),
        &[
            ("PRUSTI_CHECK_OVERFLOWS", "false"),
            ("PRUSTI_CHECK_PANICS", "false"),
        ],
        &abort_check,
    );
    pcg.comment_defaults.base().exit_status = Spanned::dummy(0).into();
    pcg.comment_defaults.base().require_annotations = Spanned::dummy(false).into();
    pcg.comment_start = "\0";
    configs.push(pcg);
    for config in &mut configs {
        config.with_args(&args);
        // Only `ui` tests have expected output files; `--bless` would write empty ones next to
        // the other tests.
        if !config.root_dir.ends_with("ui") {
            config.output_conflict_handling = ui_test::error_on_output_conflict;
        }
    }

    // A test marked `//@ known-failure`, or listed in `pcg-known-failures.txt`, does not pass yet:
    // a `pass` test does not verify, a `fail` test does not report the errors it is annotated
    // with, and a `ui` test does not produce the output in its `.stderr` and `.stdout` files.
    // Known failures are run after the other tests and succeed as long as they fail, printing
    // their first errors, and fail once they pass, so that they are no longer marked.
    let is_known_failure = |path: &Path| {
        PCG_KNOWN_FAILURES.contains(path)
            || fs::read_to_string(path).is_ok_and(|contents| contents.contains("//@ known-failure"))
    };
    let known_failure_paths = Mutex::new(BTreeSet::new());
    // The configs of the known failures, one for each directory that has some.
    let known_failure_configs = Mutex::new(BTreeMap::new());
    let result = run_tests_generic(
        configs,
        |path, config| {
            let matched = default_file_filter(path, config)?;
            if matched && is_known_failure(path) {
                known_failure_paths
                    .lock()
                    .unwrap()
                    .insert(path.to_path_buf());
                let mut config = config.clone();
                // `--bless` must not replace the expected output of a known-failing `ui` test with
                // the wrong output it produces.
                config.output_conflict_handling = ui_test::error_on_output_conflict;
                known_failure_configs
                    .lock()
                    .unwrap()
                    .insert(config.root_dir.clone(), config);
                return Some(false);
            }
            Some(matched)
        },
        per_file_config,
        (
            Box::<dyn StatusEmitter>::from(args.format),
            Gha {
                name: "prusti-tests".to_string(),
                group: true,
            },
        ),
    );
    let known_failure_paths = known_failure_paths.into_inner().unwrap();
    let known_failures = known_failure_paths.len();
    let results = KnownFailureResults::default();
    run_tests_generic(
        known_failure_configs
            .into_inner()
            .unwrap()
            .into_values()
            .collect(),
        |path, config| {
            Some(default_file_filter(path, config)? && known_failure_paths.contains(path))
        },
        per_file_config,
        RecordKnownFailures {
            results: results.clone(),
            path: PathBuf::new(),
            revision: String::new(),
        },
    )
    .ok();
    let mut fixed = vec![];
    for (path, stderr) in results.lock().unwrap().iter() {
        if !known_failure_paths.contains(path) {
            // An auxiliary file.
            continue;
        }
        let Some(stderr) = stderr else {
            println!("{} ... FIXED", path.display());
            // Reported like a failing `pass` test: annotated at the marker in the PR diff.
            let marker_line = fs::read_to_string(path)?
                .lines()
                .position(|line| line.contains("//@ known-failure"))
                .and_then(|index| NonZeroUsize::new(index + 1));
            let error = ui_test::github_actions::error(
                path.display(),
                "known failure now passes, remove its `//@ known-failure` marker or its line in \
                 `pcg-known-failures.txt`",
            );
            drop(match marker_line {
                Some(line) => error.line(line),
                None => error,
            });
            fixed.push(path.clone());
            continue;
        };
        println!("{} ... known failure", path.display());
        for line in failure_reason(stderr) {
            println!("    {line}");
        }
    }

    let cache_usage = save_verification_cache().then(|| {
        let (hits, misses) = verification_cache_hits_and_misses();
        format!("Verification cache: {hits} hits, {misses} misses")
    });

    let known_failures = format!(
        "Known failures (`//@ known-failure` and `pcg-known-failures.txt`): {known_failures}"
    );
    println!("{known_failures}");
    if let Some(cache_usage) = &cache_usage {
        println!("{cache_usage}");
    }
    if let Some(mut summary) = ui_test::github_actions::summary() {
        writeln!(summary, "\n{known_failures}")?;
        if let Some(cache_usage) = &cache_usage {
            writeln!(summary, "\n{cache_usage}")?;
        }
        if !fixed.is_empty() {
            writeln!(summary, "### Known failures that now pass")?;
            for path in &fixed {
                writeln!(summary, "* {}", path.display())?;
            }
        }
    }
    result?;
    if !fixed.is_empty() {
        ui_test::color_eyre::eyre::bail!(
            "known failures now pass, remove their markers: {fixed:?}"
        );
    }
    Ok(())
}
