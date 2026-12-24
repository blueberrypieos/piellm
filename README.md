# piellm

`pie-llm` gets small language models from their publishers and talks to them with llama.cpp.

    pie-llm list
    pie-llm chat

`chat` downloads the model first if you agree. It uses the NPU if `pienpu-ggml` is installed, no other program has the
NPU, and you are root or in the group `video`. Otherwise it uses the CPU.

- Ctrl-C stops an answer, and Ctrl-D ends.
- Each line is a question. A line that you type or paste can have 1024 characters. Longer ones can come from a file:
  `pie-llm chat < file`.
- `chat` guesses the next words from the conversation and checks up to 15 of them at once. That is faster when an answer
  repeats something, such as a corrected text. The model still chooses each word itself.
- When the model's memory is full, the oldest questions and answers go.

Small models are often wrong. Do not rely on their answers.

The programs of the package `llama-cpp` take the file:

    llama-completion -t 2 -m "$(pie-llm path)" -p "The three largest rivers of Europe are"

- Each model has a fixed version, size and SHA-256 in the file `models`. `pie-llm` accepts nothing else, and only HTTPS.
- The publishers' licences apply to the models. `pie-llm list` names them.
- Models of root are in `/var/lib/piellm`, for all users. Those of a user are in `~/.local/share/piellm`.
  `pie-llm` looks in your own directory first, then in root's. `remove` deletes only from your own.
- `get` checks a model that is here already, and gets it again if it is damaged or the list has another version.
  `path` and `chat` do not check the contents.
- `pie-llm proxy http://192.0.2.1:3128` sets a proxy for downloads, for all users if root does it. The proxy sees the
  names of the servers, but not the contents. A setting of your own comes before root's, and the variables
  `https_proxy` and `all_proxy` come before both. `no_proxy` works as in curl.
- For a proxy with a password, use `pie-llm proxy -` and type the address, so that it is not in the list of processes.
  It is stored for you alone.
- Without a name, `pie-llm` means the first model of the list.
- The models stay when the package is purged. Remove them before, or delete `/var/lib/piellm`.

## The list

One model in each line, with tabs between the fields: name, size in bytes, SHA-256, licence, publisher's repository,
commit, file, title.

## Build

    dpkg-buildpackage -a darwin-arm64 -d

Build from the unpacked source package, not from a git tree.
