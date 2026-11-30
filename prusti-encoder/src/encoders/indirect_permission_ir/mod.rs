//! The IndirectPermissionIR: the operations of a method's Viper encoding on
//! indirect predicates and the magic wands built from them, as plain data,
//! and a check of their permission consistency that runs without Viper.
//!
//! - [`ir`]: the data, which can be written to a file and read back.
//! - [`record`]: what the impure encoder writes next to every statement it
//!   emits: the statement's operations, with the PCG nodes of the
//!   predicates where the encoder handles nodes.
//! - [`finish`]: turns a method's record into the IR once the program is
//!   encoded, instantiating the bodies of the predicates and the contracts
//!   of the callees from the program's definitions, so that the IR needs no
//!   type information.
//! - [`check`]: runs the operations on the resources held along each path
//!   and reports the ones that need a resource that is not held.
//!
//! Enabled with the environment variable `INDIRECT_PERMISSION_IR=<dir>`
//! (not a `PRUSTI_` variable, which Prusti would reject): for every encoded
//! method with a body, writes `<method>.json` (the IR) and `<method>.txt` (a
//! readable text of it) to `<dir>`, and appends its findings to
//! `<dir>/findings.jsonl`.

pub mod check;
pub mod finish;
pub mod ir;
pub mod record;

use std::io::Write;

/// Finishes, checks and writes the IR of every method the encoder recorded,
/// if enabled.
pub fn run<'vir>(
    program: &task_encoder::Program<'vir>,
    records: &[std::rc::Rc<record::Method<'vir>>],
) {
    let Ok(dir) = std::env::var("INDIRECT_PERMISSION_IR") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    vir::with_vcx(|vcx| {
        let simplify = program.simplify_ctx();
        let finisher = finish::Finisher::new(vcx, program, &simplify);
        let mut findings_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("findings.jsonl"))
            .ok();
        for record in records {
            let ir = finisher.method(record);
            let report = check::check_report(&ir);
            let file_name: String = ir
                .method
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let _ = std::fs::write(dir.join(format!("{file_name}.json")), ir.to_json());
            let _ = std::fs::write(dir.join(format!("{file_name}.txt")), ir.show());
            if let Some(file) = &mut findings_file {
                let line = serde_json::json!({
                    "method": ir.method,
                    "findings": report.findings,
                    "matches": report.counts,
                    "counts": check::count(&report.findings)
                        .into_iter()
                        .map(|(k, n)| (format!("{k:?}"), n))
                        .collect::<std::collections::BTreeMap<_, _>>(),
                });
                let _ = writeln!(file, "{line}");
            }
        }
    });
}
