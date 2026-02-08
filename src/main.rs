use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    env, fs,
    process::{self, Command},
};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    // record message
    let mut messages = vec![serde_json::json!({
        "role": "user",
        "content": args.prompt
    })];

    loop {
        let response: Value = client
            .chat()
            .create_byot(json!({
                "model": "anthropic/claude-haiku-4.5",
                "messages": messages,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "description": "Read and return the contents of a file.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "file_path": {
                                        "type": "string",
                                        "description": "The path to the file to read."
                                    }
                                },
                                "required": ["file_path"]
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "Write",
                            "description": "Write content to a file",
                            "parameters": {
                                "type": "object",
                                "required": ["file_path", "content"],
                                "properties": {
                                    "file_path": {
                                        "type": "string",
                                        "description": "The path of the file to write to"
                                    },
                                    "content": {
                                        "type": "string",
                                        "description": "The content to write to the file"
                                    }
                                }
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "Bash",
                            "description": "Execute a shell command",
                            "parameters": {
                                "type": "object",
                                "required": ["command"],
                                "properties": {
                                    "command": {
                                        "type": "string",
                                        "description": "The command to execute"
                                    }
                                }
                            }
                        }
                    }
                ]
            }))
            .await?;

        // Record the assistant response
        messages.push(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": response["choices"][0]["message"]["tool_calls"]
        }));

        if let Some(tool_array) = response["choices"][0]["message"]["tool_calls"].as_array() {
            for tool_call in tool_array {
                match tool_call["function"]["name"].as_str().unwrap_or("") {
                    "Read" => {
                        let arguments = tool_call["function"]["arguments"].as_str().unwrap();
                        let args_json: serde_json::Value = serde_json::from_str(arguments).unwrap();
                        let file_path = args_json["file_path"].as_str().unwrap();
                        let file_content = std::fs::read_to_string(file_path).unwrap();
                        messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": tool_call["id"].as_str().unwrap(),
                            "content": file_content,
                        }));
                    }
                    "Write" => {
                        let arguments = tool_call["function"]["arguments"].as_str().unwrap();
                        let args_json: serde_json::Value = serde_json::from_str(arguments).unwrap();
                        let file_path = args_json["file_path"].as_str().unwrap();
                        let content = args_json["content"].as_str().unwrap();

                        // write content to file_path if no exists create file and if exists overwrite
                        let _ = fs::write(file_path, content);
                        messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": tool_call["id"].as_str().unwrap(),
                            "content": "OK"
                        }));
                    }
                    "Bash" => {
                        let arguments = tool_call["function"]["arguments"].as_str().unwrap();
                        let args_json: serde_json::Value = serde_json::from_str(arguments).unwrap();
                        let command = args_json["command"].as_str().unwrap();
                        let child_process = Command::new("sh")
                            .arg("-c")
                            .arg(command)
                            .output()
                            .expect("failed to execute process");
                        if child_process.status.success() {
                            messages.push(serde_json::json!({
                                "role": "tool",
                                "tool_call_id": tool_call["id"].as_str().unwrap(),
                                "content": String::from_utf8_lossy(&child_process.stdout).to_string(),
                            }));
                        } else {
                            break;
                        }
                    }
                    _ => todo!(),
                }
            }
        } else if let Some(content) = response["choices"][0]["message"]["content"].as_str() {
            println!("{}", content);
            break;
        }
    }

    Ok(())
}
