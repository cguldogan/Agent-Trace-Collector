//! Standalone `atc` CLI entrypoint (`web` | `worker` | `push` | `import` | `healthcheck`).

mod import;
mod judge;
mod proxy;
mod push;
mod tls;
mod web;
mod worker;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "atc",
    version,
    about = "Agent Trace Collector standalone Rust runtime (web, worker, push, healthcheck)"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run dual-protocol HTTP+HTTPS dashboard, REST API, and capture proxy server
    Web {
        #[arg(long, env = "PORT", default_value_t = 8430)]
        port: u16,
    },
    /// Run background collector, LLM judge, auto-scrub, and backup worker
    Worker {
        #[arg(long)]
        once: bool,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        backup_now: bool,
        #[arg(long)]
        restore_backup: Option<std::path::PathBuf>,
        #[arg(long)]
        check_heartbeat: bool,
    },
    /// Push local laptop agent traces to a remote collector server
    Push(Box<push::PushArgs>),
    /// Import an external dataset (Hugging Face Hub, Parquet, JSONL) into isolated external tables
    Import(import::ImportArgs),
    /// Check container health (worker heartbeat by default, or --web for HTTP /healthz)
    Healthcheck {
        #[arg(long)]
        web: bool,
        #[arg(long, env = "PORT", default_value_t = 8430)]
        port: u16,
    },
}

async fn check_web_health(port: u16) -> Result<(), String> {
    let url = format!("http://127.0.0.1:{port}/healthz");
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(4))
        .build()
        .map_err(|e| format!("http client error: {e}"))?;
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("healthcheck request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("healthcheck returned HTTP {}", resp.status()));
    }
    Ok(())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let res = match cli.command {
        Some(Command::Web { port }) => web::run_web_server(port).await,
        Some(Command::Worker {
            once,
            force,
            dry_run,
            backup_now,
            restore_backup,
            check_heartbeat,
        }) => {
            if check_heartbeat {
                worker::check_heartbeat().await
            } else {
                let opts = worker::WorkerOptions {
                    once,
                    force,
                    dry_run,
                    backup_now,
                    restore_backup,
                    ..worker::WorkerOptions::default()
                };
                worker::run_worker_with_options(opts).await
            }
        }
        Some(Command::Push(args)) => push::run_push(*args).await,
        Some(Command::Import(args)) => import::run_import_cli(args).await,
        Some(Command::Healthcheck { web, port }) => {
            if web {
                check_web_health(port).await
            } else {
                worker::check_heartbeat().await
            }
        }
        None => {
            println!("atc ready (subcommands: web, worker, push, import, healthcheck)");
            Ok(())
        }
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
