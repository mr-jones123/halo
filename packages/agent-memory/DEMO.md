# Satoru demo

Satoru keeps a coding agent's memory as markdown notes in `~/.satoru/memory`. The writer model, Ministral-3-8B
post-trained with Halo, runs on this machine under mistral.rs; Claude Code reaches it through an MCP server and a
SessionEnd hook.

## Set up, once

1. mistral.rs 0.9.5, the Metal build on a Mac: from the
   [release](https://github.com/EricLBuehler/mistral.rs/releases/tag/v0.9.5), check its SHA-256 against the one
   GitHub lists, and put `mistralrs` on PATH or in `~/.satoru/bin`.
2. Satoru: `uv tool install ./packages/agent-memory`.
3. The MCP server: `claude mcp add satoru -- satoru mcp`.
4. The hook, in `~/.claude/settings.json`, so every session is remembered when it ends:

   ```json
   "hooks": {"SessionEnd": [{"hooks": [{"type": "command", "command": "satoru remember --from-hook"}]}]}
   ```

## Run

```bash
satoru start          # first run downloads the 5.2 GB model, then serves it on 127.0.0.1:1234
```

On a 16 GB Mac, Metal gets about 7 GB, and other apps take from it. If `satoru start` says the model does not
fit, close large apps or run `sudo sysctl iogpu.wired_limit_mb=11000` (it resets at the next restart).

## Three sessions

1. Decide things: a port, a config path, the person to ask. End the session. The hook starts `satoru remember`
   in the background; about a minute later the notes appear (`~/.satoru/memory`, log in `~/.satoru/remember.log`).
2. In a new session, ask about one of them. Claude calls `recall`, which searches the notes with no model call.
3. Change one of them, end the session, then ask Claude to call `dream`. The note holds the new value with the old
   one as history, and the index stays small.

## Limits

The window is 8,192 tokens on a 16 GB Mac, so `remember` keeps the most recent 12,000 characters of a session.
The scores in `competition/SUBMISSION.md` were measured on CUDA (Q4_K_M under mistral.rs: 0.875 end to end on the
eval seeds); this Metal setup was checked for prompt-token parity and speed only (about 12 tokens/s on an M4).
