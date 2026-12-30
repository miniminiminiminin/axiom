# ax-cli

Portable standalone command-line interface (`ax`) for the AX formula language and geometry engine.

Resolves `use` imports relative to explicit `-I` paths, the input file's directory, the current working directory, `AX_STDLIB`, and `<exe_dir>/stdlib` — with zero hardcoded repository paths.

```text
ax check   <file.ax|dir> [--json] [-I DIR]
ax run     <file.ax> [--func NAME] [--args X,Y,...] [--ticks N] [--buffer NAME] [DIAL=V ...]
ax mesh    <file.ax> [--mesh NAME] [--fine MM|auto] [--within MM] [--prove] [--out FILE.glb|FILE.obj] [DIAL=V ...]
ax compile <file.ax> --target cuda|wgsl|hlsl|glsl|rust [--func NAME] [--live] [--runtime PATH] [--out FILE] [DIAL=V ...]
ax pack    <file.ax> [--out FILE.ax|-] [--lowered] [--json] [DIAL=V ...]
ax info    <file.ax>
```
