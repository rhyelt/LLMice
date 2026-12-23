mod anthropic;
mod api;
mod auth;
mod cli;
mod connect;
mod create;
mod engine;
mod gguf;
mod http;
mod pull;
mod store;
mod sys;
mod tls;
mod util;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(cli::main(args));
}
