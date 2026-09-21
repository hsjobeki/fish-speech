# Agent guidelines

## Development style

Follow red-green-refactor TDD:

1. **Red** — write the test first, run it, watch it fail for the right
   reason. A test that fails because the symbol is undefined does **not**
   count; the assertion you care about must be reached.
2. **Green** — write the minimum code to make it pass.
3. **Refactor** — clean up with the test still green.

Select the test by the behaviour you changed. When no test covers that
behaviour, write the missing one first. Never run an unrelated test and
present its green result as evidence.

## Tests

`tests/` uses `unittest`, not pytest. Name a new file `tests/test_*.py`
and a new method `test_*`, so `unittest discover` finds it.

This workstation cannot run the suite. It has no GPU, no torch, and no
uv; `python3` imports nothing from `pyproject.toml`. Every test that
imports torch runs on the dgx-spark.

## Test host: dgx-spark

`ssh root@dgx-spark.clan`. NixOS on aarch64, NVIDIA GB10, 20 cores. It
runs `fish-speech.service`, the API server from
`~/git/comfyui-fish-speech`.

The host carries no `python3` on `PATH`. The interpreter and the
dependency set come out of that service's wrapper script, so the
commands below read both from the running unit instead of pinning a
store path.

Copy the working tree. This workstation has no `rsync`, so tar over ssh
is the transfer:

```
cd ~/git/fish-speech
ssh root@dgx-spark.clan 'rm -rf /tmp/fish-speech-agent && mkdir -p /tmp/fish-speech-agent'
tar -cz --exclude=.git --exclude=node_modules --exclude=__pycache__ . \
  | ssh root@dgx-spark.clan 'tar -xz -C /tmp/fish-speech-agent'
```

Move the `loralib` import into the two functions that use it. nixpkgs
carries no loralib, and `llama.py` imports `lora.py` at module load, so
the copy fails to import without this. `nix/package.nix` in
`~/git/comfyui-fish-speech` applies the same edit in its `postPatch`:

```
ssh root@dgx-spark.clan 'cd /tmp/fish-speech-agent \
  && sed -i fish_speech/models/text2semantic/lora.py \
       -e "/^import loralib as lora$/d" \
       -e "s/^\(def \(_replace_embedding\|setup_lora\)(.*\)$/\1\n    import loralib as lora/" \
  && test "$(grep -c "^    import loralib as lora$" fish_speech/models/text2semantic/lora.py)" = 2'
```

Run the suite:

```
ssh root@dgx-spark.clan 'set -e
cd /tmp/fish-speech-agent
WRAP=$(grep -o "/nix/store/[^ ]*fish-speech-2[^/]*/bin/fish-speech-api-server" \
  $(systemctl cat fish-speech.service | sed -n "s/^ExecStart=//p"))
DEPS=$(sed -n "s/^export PYTHONPATH=.\(.*\).$/\1/p" $WRAP)
PY=$(sed -n "s/^exec \"\(.*python3[^\"]*\)\".*/\1/p" $WRAP)
PYTHONPATH=/tmp/fish-speech-agent:$DEPS PYTHONNOUSERSITE=true \
  $PY -m unittest discover -s tests -v'
```

Replace `discover -s tests` with `tests.test_<subject>` to run one file.
The last verified run was 7 tests, `OK`, on torch 2.12.0 with
`torch.cuda.is_available()` true.

The spark runs versions newer than the pins in `pyproject.toml`: python
3.14, torch 2.12.0, torchaudio 2.11.0, transformers 5.14.1. A test must
pass against that set.

Write under `/tmp` only. Do not restart `fish-speech.service`,
`comfyui.service` or `comfy-serve.service`: a restart drops the loaded
checkpoints and interrupts the user's own work.

## Boundaries on the machine and its config

The machine config lives in `~/git/dotfiles`
(`machines/dgx-spark/fish-speech.nix`, `machines/dgx-spark/configuration.nix`).
The agent reads it and never edits it, never rebuilds and never applies
it. When a change needs a config change, say which file and which line,
and stop.

`~/git/comfyui-fish-speech` packages this repo for the spark.
`nix/package.nix` pins `src` with `fetchFromGitHub` on a rev plus a
hash; the rev tracks a commit of this repo. A source change therefore
reaches the running service in three steps the user performs:

1. push the commit to `origin` (`hsjobeki/fish-speech`);
2. bump `rev` and `hash` in `~/git/comfyui-fish-speech/nix/package.nix`;
3. apply the dotfiles config to `dgx-spark`.

Report the new commit and let the user run those steps. Testing a change
does not need them: the copy under `/tmp/fish-speech-agent` runs the
working tree against the packaged dependencies.

## aarch64 builds

Run every aarch64 build on the spark. It has nix with flakes enabled,
`max-jobs = auto` and `cores = 0`. This workstation is x86_64 and has no
cross setup, and the `aarch64-linux` builder in its `/etc/nix/machines`
is not the GB10 target.

## Formatting

`.pre-commit-config.yaml` runs isort with `--profile=black`, then black,
then end-of-file and line-ending fixers. Neither tool is installed here;
get them from nixpkgs and touch only the files you changed:

```
nix run nixpkgs#isort -- --profile=black <files>
nix run nixpkgs#black -- <files>
```
