from typing import List
import argparse
import os

from utils.jsonl_utils import read_jsonl


def print_messages(messages: List):
    iters = 0
    for message in messages:
        if message["role"] == "system" or \
                message["role"] == "user" or \
                message["role"] == "tool":
            msg = message["message"]
            print(f"""====== {iters} {msg["role"]} ======""")
            print(msg["content"])
            print("\n\n")

        elif message["role"] == "assistant":
            msg = message["message"]
            print(f"""====== {iters} {msg["role"]} ======""")
            print(message["usage"])
            print("\n")
            print(msg["content"])
            print("\n\n")

            if msg.__contains__("tool_calls"):
                for tool_call in msg["tool_calls"]:
                    print(f"""------ tool call ------""")
                    print(tool_call["function"]["name"])
                    print(tool_call["function"]["arguments"])
                    print("\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results_gpt-5-mini_minimal")
    parser.add_argument("--name", type=str, default="RepoAgent")
    parser.add_argument("--run_id", type=str, default="0")
    parser.add_argument("--instance_id", type=str, default="astropy__astropy-12907")
    args = parser.parse_args()

    msg_file = os.path.join(args.results_dir, args.instance_id, args.run_id, f"{args.name}.jsonl")
    if not os.path.exists(msg_file):
        raise ValueError(f"{msg_file} does not exists.")
    messages = read_jsonl(msg_file)
    print_messages(messages)
