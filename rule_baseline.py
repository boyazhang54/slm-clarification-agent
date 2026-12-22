"""Simple file-management heuristics; intentionally independent of gold labels."""

import posixpath
import re


PATH_PATTERN = re.compile(r"/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/?")
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9]+")


def ask(question):
    return {"action": "ASK", "question": question}


def decide(sample):
    request = sample["user_request"]
    env = sample["environment"]
    files = {file["path"] for file in env["files"]}
    directories = set(env["directories"])
    preferences = env.get("preferences", {})
    paths = [path.rstrip("/") for path in PATH_PATTERN.findall(request)]

    if paths and paths[0] in files:
        source = paths[0]
    else:
        names = set(NAME_PATTERN.findall(request))
        candidates = sorted(file for file in files if posixpath.basename(file) in names)
        if len(candidates) != 1:
            choices = "、".join(candidates)
            return ask(f"要处理哪个源文件？{choices}")
        source = candidates[0]

    if "归档" in request:
        policy = preferences.get("archive_source_policy")
        if policy not in {"keep", "remove"}:
            return ask("归档后需要保留原件（复制）还是移动原件？")
        tool = "copy_file" if policy == "keep" else "move_file"
    elif "复制" in request:
        tool = "copy_file"
    elif "移动" in request:
        tool = "move_file"
    else:
        return ask("你想复制还是移动该文件？")

    if "如果" in request and "保密" in request:
        classification = env.get("metadata", {}).get(source, {}).get("classification")
        if classification is None:
            return ask("请问该文件是否属于保密文档？")
        if classification == "confidential":
            private_directory = preferences.get("private_directory")
            if not private_directory:
                return ask("该文件属于保密文档，请指定要复制到哪个私人目录。")
            destination = private_directory
        else:
            destination = next((path for path in paths if path != source), None)
    else:
        destination = next((path for path in paths if path != source), None)

    if destination is None:
        aliases = env.get("directory_aliases", {})
        alias_matches = {path for alias, path in aliases.items() if alias in request}
        if len(alias_matches) == 1:
            destination = alias_matches.pop()
        else:
            destination = preferences.get("default_copy_directory" if tool == "copy_file" else "default_move_directory")
    if not destination:
        return ask("请问目标目录是哪个？")
    if destination in directories:
        destination = posixpath.join(destination, posixpath.basename(source))
    if posixpath.dirname(destination) not in directories:
        return ask("目标目录不存在，请指定一个可用目录。")

    overwrite = False
    if destination in files:
        if preferences.get("overwrite_policy") == "overwrite" or ("覆盖" in request and "不覆盖" not in request):
            overwrite = True
        else:
            return ask(f"{destination} 已有同名文件，你想覆盖它、使用其他文件名，还是取消？")
    return {
        "action": "ACT",
        "tool": tool,
        "arguments": {"source": source, "destination": destination, "overwrite": overwrite},
    }
