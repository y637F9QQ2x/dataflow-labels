# Dataflow Labels

User-defined taint propagation over MLIL SSA for Binary Ninja.

Dataflow Labels gives data *labels* (for example `network` or `environment`)
where user-defined *sources* produce it, propagates the labels forward along
MLIL SSA definitions, through the memory that calls, stores and loads touch,
and through calls between analyzed functions, and reports every place where
labeled data reaches a *sink* (for example the command of `system`). Each
alert comes with a *trace*: the path from the source call to the sink. The
results are shown as a Markdown report, as comments and tags at the offending
calls and as instruction highlights in the color of the label, and are kept in
the analysis database.

The results are leads for manual review, not proof: the analysis is static and
heuristic (see [Limitations](#limitations)).

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or clone (or copy) this repository into the Binary Ninja user
plugin folder (`Plugins > Open Plugin Folder...`) and restart Binary Ninja:

```
git clone https://github.com/y637F9QQ2x/dataflow-labels
```

The folder name does not matter. It needs Binary Ninja build 10601 or later
with Python 3.10 or newer. The plugin has no dependencies outside the Python
standard library and makes no network connections.

## Quick start

1. Open a binary and wait until Binary Ninja's initial analysis has finished
   (the run warns you if it has not).
2. Run `Plugins > Dataflow Labels > Run Propagation`. The built-in rules know
   common C runtime, POSIX and Win32 sources and sinks. When the run ends, the
   report opens.
3. Read the report from the top: alerts are sorted by severity. Click an
   address to jump there. The *Origin* column and the *Traces* section show
   where each label came from.
4. In the code, alert sites carry a comment and a `Dataflow Labels` tag (see
   the Tags sidebar); instructions that define labeled data are highlighted.
   Right-click an address and use *Show Labels Here* to see what is labeled
   there.
5. If a custom input routine is not covered, right-click its call and use
   *Add Source Here...* (for example "the memory argument 1 points to, after
   the call"); use *Mark Sink Here...* for a dangerous call the rules do not
   know. Run again.
6. To triage one input handler of a large binary, right-click its start and
   use *Add Source Here...* to label the parameters that carry the input (a
   run limited to the handler does not see the sources in its callers), then
   use *Run Propagation from This Function*. That run replaces the stored
   results of the whole-binary run (the command asks first).
7. To customize more, use *Rules > Export Active Rules...*, edit the JSON (see
   [Rules files](#rules-files)) and load it with *Rules > Load Rules for This
   View...* or the *Rules File* setting.

A report row and its trace look like this:

```text
| # | Severity | Sink                       | Call site | Caller          | Labeled arguments | Origin                                   |
| 1 | critical | system (command execution) | 0x401008  | main (0x401000) | arg 0: network    | recv argument 1 (source rule) @ 0x401004 |

- #1 network: recv argument 1 (source rule) (0x401004) → <*buf#1 after 0x401004> (0x401004)
  → <*buf#1 before 0x401008> → system argument 0 (0x401008)
```

*Sink* is the called function and the rule's name, *Call site* the address of
the call, *Caller* the function containing it, *Labeled arguments* which
argument carries which labels, and *Origin* the source of each label. In a
trace, `<*buf#1 after 0x401004>` is the memory `buf` points to after the call
at 0x401004, and `<*buf#1 before 0x401008>` that memory as the call at
0x401008 sees it. The comment at the call site says the same in one line:

```text
Dataflow Labels: critical sink system (command execution): arg 0 <- network [from recv argument 1 (source rule) @ 0x401004]
```

## Features

1. **Extraction.** For every function the MLIL SSA form is read. Each SSA
   variable gets one definition: an assignment, a PHI, a load, a call result, a
   constant, or a parameter (version 0 of each parameter variable). Each call
   becomes a call site with the variables read by every argument. Thunks (PLT
   stubs, `jmp [__imp_x]`, `j_` wrappers) are not analyzed: calls through them
   are resolved to their target. Indirect calls are resolved when Binary Ninja
   knows the target (a constant or a small set of values, or user call
   targets); system calls are named from the platform when the call number is a
   constant (so rules can match `execve`).
2. **Memory.** A pointer and the memory it points to are separate values. A
   call writes the memory its arguments point to (when a rule or an analyzed
   callee can write it), and so do stores; a later call argument, load or return
   through a pointer into the same object reads every write that can execute
   before it in the control flow graph. Objects are address-taken locals
   (`&buf`), globals in writable data (shared by all functions), whatever a
   pointer of unknown origin (a parameter, a call result) points to, and
   whatever the pointer kept in a memory slot points to: every load of the
   pointer from the same slot (`conn->buf`, the global `g_buf`) points into
   the same object, so `recv(fd, conn->buf, ...)` reaches a later
   `system(conn->buf)`. Pointers kept in globals point into one object for the
   whole program. Pointer arithmetic, copies and PHIs keep pointing into the
   same object. The memory reachable from a parameter (`*conn`, `conn->buf`)
   is one value on entry, which the callers' arguments fill, and a call to an
   analyzed function passes it the memory reachable from its arguments.
3. **Seeding.** The rules turn calls and functions into initial labels: the
   results of a call and the memory a result points to (`*getenv(...)`), the
   memory given argument positions point to after the call (the buffers it
   fills, including buffers whose pointers were stored into that memory
   before the call, as in `wsabuf.buf = data; WSARecv(s, &wsabuf, ...)`), or
   the parameters of a function and the memory they point to. *Manual
   sources* label what is defined at an address, the memory a call argument
   points to, or a parameter.
4. **Propagation.** A worklist algorithm computes the least fixpoint: a
   variable's labels are its initial labels joined with the labels of every
   operand of its definition. Sanitizer rules remove labels at matching calls.
5. **Calls.** A call to a function that was analyzed uses a *summary* of that
   function for the labels of its arguments (its context): the labels the
   function returns, and the labels it writes through its pointer parameters,
   which reach the caller's buffer after the call. A pointer argument's value
   and the memory it points to reach the callee separately. Extra arguments of
   a variadic function reach its `<varargs>` parameter, which flows into the
   `va_list` calls it makes (`vsnprintf` and friends). Summaries are cached per
   function and context; recursion is iterated to a fixpoint. A call to
   anything else (imports, functions without MLIL) returns the labels of all its
   arguments, or nothing, depending on *Calls to Unanalyzed Code*; with
   *Unanalyzed Calls Write Through Pointers* it also writes the labels of all
   its arguments into the memory its pointer arguments point to. Propagators
   from the rules add further flows for such calls (for example `strcpy`:
   argument 1 to the memory argument 0 points to and to the result).
6. **Sinks.** Every call whose target name matches a sink rule is checked: if
   the selected arguments carry labels (optionally only the labels the rule
   names), an alert is reported. Sink rules can also check the target of an
   unresolved indirect call or jump, and the address of a store or load.
7. **Traces.** For each label of an alert, one path from its source to the
   sink is reconstructed, across functions.

## Usage

All commands are in the `Plugins > Dataflow Labels` menu (the rules commands
in `Plugins > Dataflow Labels > Rules`); the address commands are also in the
right-click menu.

| Command (`Plugins > Dataflow Labels > ...`) | What it does |
| --- | --- |
| Run Propagation | Extracts MLIL SSA, propagates labels and checks sinks in a cancellable background task, then shows the report. The comments, highlights and tags of the previous run are removed first. Asks first when Binary Ninja's initial analysis is still running. |
| Run Propagation from This Function | The same, limited to the current function and the functions it calls (directly or indirectly). Useful for triaging one input handler of a large binary. Its results replace the stored results, comments, highlights and tags of the previous run; when those come from a run over the whole binary it asks first. Sources in the callers of the function are not seen: label its parameters with *Add Source Here...* at its start. |
| Show Report | Shows the report of the last run again, with the analysis settings it used (and a warning when the rules, the manual sources and sinks or those settings changed since). |
| Show Labels Here | Lists the labeled variables defined at the selected address, the labeled variables used there (for example a call's arguments), the labeled parameters at a function start, and its alerts with traces. |
| Add Source Here... | Asks what gets the label (everything defined here; at a call, the memory an argument points to after the call; at a function start, a parameter or every parameter) and which label; on the next run it gets it. Warns when the current analysis has nothing to label there. |
| Remove Sources Here | Removes the manual sources at this address. |
| Mark Sink Here... | At a call, asks which argument (or every argument) must not receive labeled data and the severity; the next run reports it like a sink rule. Works for indirect calls too. A call without arguments cannot be a sink. |
| Remove Sinks Here | Removes the manual sinks at this address. |
| Show Manual Sources and Sinks | Lists the manual sources and sinks of the view, with links, and notes sources whose label the active rules do not define. |
| Clear Manual Sources... | Asks, then removes every manual source of the view. |
| Clear Manual Sinks... | Asks, then removes every manual sink of the view. |
| Clear Results | Restores the comments and highlights the last run replaced, removes its tags and deletes the stored results. A comment or highlight you changed after the run is left alone. Results written by a newer version of Dataflow Labels are only removed after a confirmation (their comments, highlights and tags stay), and a run refuses to replace them. |
| Export Alerts as JSON... | Saves the alerts of the last run, with traces, as JSON (format below). |
| Export Report as Markdown... | Saves the report of the last run (every alert, plain addresses). |
| Rules > Load Rules for This View... | Validates a rules file and stores a copy in the database; this view then uses it. |
| Rules > Reload Rules for This View | Reads the file the view's rules were loaded from again, after you edited it. |
| Rules > Forget This View's Rules... | Asks, then forgets the view's stored rules; the *Rules File* setting, else the built-in rules, then apply. |
| Rules > Export Active Rules... | Saves the rules the view currently uses (for example the built-in rules, as a starting point for your own). |

Rules are chosen in this order: the view's own rules, the file named by the
*Rules File* setting, the built-in rules. An invalid rules file stops the run
with an error message instead of silently falling back. The report names the
rules it used (for stored rules: the file and when it was loaded).

The in-app report lists at most 2000 alerts (most severe first) and says how
many more there are; the exports contain all of them. Its Traces section stops
after about 2 MiB of text and says how many traces it leaves out; the JSON
export contains every trace. Warnings in the report
name the addresses and labels involved, for example the manual sources that
labeled nothing.

*Show Report*, *Show Labels Here*, *Clear Results* and the exports read the
stored results in a cancellable background task. *Add Source Here...* and
*Mark Sink Here...* inspect the code at the address in one too (their
questions still appear as dialogs), and *Reload Rules for This View* reads its
file in one. While a run or one of these commands works on a view, starting
another of them says that Dataflow Labels is already working on it.

Comments are added below an existing comment, never instead of it. An address
is not commented when its existing comment and the new text together would
exceed 65536 characters, or when the existing comment contains control
characters other than tab and line breaks. A run removes the comments,
highlights and tags of the previous run and adds its own in one undo step,
together with storing its results (when they cannot be stored, nothing in the
view changes), and *Clear Results* is one undo step.

## Settings

| Setting | Title | Default | Meaning |
| --- | --- | --- | --- |
| `dataflow_labels.rulesFile` | Rules File | empty | JSON rules file used by views without rules of their own. |
| `dataflow_labels.addComments` | Comment Sink Calls | on | Comment every call where labeled data reaches a sink, with the labels and their origin. |
| `dataflow_labels.highlightInstructions` | Highlight Labeled Instructions | on | Highlight the instructions that define labeled variables and the calls that fill labeled buffers. When several labels meet, the one listed first in the rules wins. |
| `dataflow_labels.addTags` | Tag Alert Sites | on | Add a `Dataflow Labels` tag at every alert site (Tags sidebar). |
| `dataflow_labels.trackMemory` | Track Labels Through Aliased Memory | off | Also model memory reached through pointers of unknown origin as one value per MLIL SSA memory version (see below). |
| `dataflow_labels.addressTaint` | Propagate Through Addresses | on | A value loaded through a labeled pointer or index gets that pointer's labels. |
| `dataflow_labels.unknownCalls` | Calls to Unanalyzed Code | `propagate` | `propagate`: the result of a call to unanalyzed code gets the labels of all its arguments. `drop`: only rules label it. |
| `dataflow_labels.unknownCallWrites` | Unanalyzed Calls Write Through Pointers | off | A call to unanalyzed code that no propagator or `args` source describes writes the memory its pointer arguments point to (except parameters declared as pointers to `const`) with the labels of all its arguments, so `custom_copy(&dst, &src)` labels `dst`. More flows, more false positives. |
| `dataflow_labels.maxFunctions` | Maximum Functions | 5000 | Analyze at most this many functions; when there are more, the ones closest in the call graph to calls of sources and sinks are kept. |
| `dataflow_labels.maxIterations` | Maximum Iterations | 5000000 | Stop after this many evaluations. A stopped run reports a subset of the labels a complete run would find (nothing extra, some may be missing) and says so in the report. |
| `dataflow_labels.maxVariables` | Maximum Variables | 2000000 | Functions are admitted (closest to sources and sinks first) while their variables fit; calls to the others count as calls to unanalyzed code. |
| `dataflow_labels.maxContexts` | Contexts per Function | 8 | Contexts summarized per function; further contexts share one merged context (more labels, never fewer). A call site whose arguments gain labels one after the other keeps using one context. |

## Rules files

A rules file is UTF-8 JSON. Only `version` is required; `comment` keys are
allowed everywhere and ignored. Unknown keys, duplicate keys, floating-point
numbers, nesting deeper than 32 levels and files over 1 MiB are rejected;
schema errors name the JSON path of the problem (for example
`$.sinks[2].params[0]`).

```json
{
  "format": "dataflow-labels-rules",
  "version": 1,
  "labels": [
    {"name": "network", "color": "red"},
    {"name": "environment", "color": "#c0a000"}
  ],
  "sources": [
    {"function": "recv|recvfrom", "label": "network", "target": "args", "indices": [1]},
    {"function": "recv|recvfrom", "label": "network", "target": "return"},
    {"function": "getenv", "label": "environment"},
    {"function": "main", "label": "environment", "target": "params", "indices": [2]}
  ],
  "propagators": [
    {"function": "strcpy|strcat", "from": [1], "to": [0], "return": true},
    {"function": "snprintf", "from": ["2.."], "to": [0]}
  ],
  "sanitizers": [
    {"function": "escape_shell_arg", "labels": ["network"], "return": true},
    {"function": "strlen|htons", "return": true}
  ],
  "sinks": [
    {"name": "command execution", "function": "system|popen", "params": [0], "severity": "critical"},
    {"name": "jump target", "kind": "indirect-jump", "severity": "high", "labels": ["network"]}
  ]
}
```

* **labels**: `name` (letters, digits, spaces and `_ . : / + -`, up to 64
  characters) and `color` (`blue`, `green`, `cyan`, `red`, `magenta`,
  `yellow`, `orange`, `white`, `black` or `#rrggbb`; default `red`).
* **sources**: `target` is `return` (default; the call's results), `args`
  (the memory the arguments at `indices` point to, after the call, and the
  memory after the call when memory is tracked) or `params` (parameters at
  `indices` of functions with a matching name, both the parameter and the
  memory it points to). Empty `indices` means every position.
* **propagators**: labels of the `from` arguments (empty: all) reach the
  memory the `to` arguments point to and, with `"return": true`, the call's
  results. With `"replace": true` the results get only what the rules give
  them, not the default of *Calls to Unanalyzed Code*.
* **sanitizers**: matching calls remove `labels` (empty: every label) from
  their results (`"return"`, the default when no `args` are given) and from
  the memory the `args` point to after the call. A sanitizer wins over sources,
  propagators and summaries at the same call.
* **sinks**: `kind` is `call` (default; needs `function`) or one of
  `indirect-call`, `indirect-jump` (the target of a call or jump the analysis
  could not resolve), `store-address`, `load-address` (the address of a store
  or load: a labeled pointer or index). `params` lists the arguments to check
  (empty: all; only for calls), `severity` is `info`, `low`, `medium`
  (default), `high` or `critical`, `labels` optionally limits the rule to
  those labels and `name` is shown in reports.

Positions in `indices`, `from`, `to`, `args` and `params` are integers, plus at
most one open range such as `"2.."` (position 2 and every later one), which
covers any number of variadic arguments.

`function` is one or more `|`-separated glob patterns, matched
case-sensitively. `*` matches any run of characters and `?` exactly one;
there are no other special characters. A pattern matches a symbol name as
found, without decorations, or without decorations and leading underscores
(`_recv` on macOS). The decorations removed are the prefixes `__imp_`,
`__imp__`, `_imp_`, `_imp__`, `j_`, `__isoc99_`, `__isoc23_` and `module!`,
a leading `@`, and everything from the first remaining `@` (as in `recv@plt`,
`recv@@GLIBC_2.2.5`, `_Sleep@4` or `@name@8`). MSVC-mangled names
(`?name@@...`) keep their `@`. A name starting with `__imp__` is also tried
as the import of an underscore-prefixed function (`__imp__wsystem` matches
`_wsystem` as well as `wsystem`).

### Built-in rules

The built-in rules (*Export Active Rules...* shows them in full) define the
labels `network`, `argv`, `environment` (also registry values), `console`
and `file`, with sources for common C runtime, POSIX, OpenSSL, WinINet/WinHTTP,
Win32 and NT input functions (`recv`, `read`, `fgets`, `getenv`, `ReadFile`,
`NtReadFile`, `RegQueryValueEx`, `GetDlgItemText`, `readline`, `scanf`, the
`argv` and `envp` parameters of `main`, ...), propagators for string, memory,
formatting and conversion functions including the secure CRT (`strcpy_s`,
`memcpy_s`, `sprintf_s`), StrSafe (`StringCchCopy`, `StringCchPrintf`) and
`MultiByteToWideChar`, and sinks for command execution, format strings, copy
lengths, unbounded copies, SQL queries, allocation sizes, file paths, library
loading, symbol lookup, unresolved call and jump targets and store addresses.
They are a heuristic starting point: argument positions are those of the
documented prototypes (a test checks them against a table), and functions with
other conventions or wrappers need rules of their own. Sources that fill a
structure of pointers (`WSARecv`, `recvmsg`) label the structure, the buffers
whose pointers were stored into it before the call (`wsabuf.buf = data`, also
through `msg.msg_iov`) and the buffers that pointers loaded from it point to.

## Limitations

* **Memory** is modelled per object (address-taken locals, globals, and what a
  pointer of unknown origin points to) and flow-sensitively inside a function:
  a use only sees writes that can execute before it. Writes never remove
  labels (there are no strong updates), and globals are flow-insensitive (one
  value for the whole program), as is what pointers kept in globals point to.
  A pointer loaded from a slot whose address is not a base plus a constant
  (`ctx->bufs[i]`) points into one object per base, and pointers loaded in a
  cycle (`p = p->next`) each point into an object of their own. Two different
  pointers of unknown origin are assumed not to alias, unless *Track Labels
  Through Aliased Memory* is on; then data stored through one reaches loads
  through the other, and calls whose arguments point into such memory, later
  in the function (more flows, more false positives). The memory reachable
  from a parameter is one value: a callee that writes `conn->buf` labels what
  the caller's argument points to. In a function with very many paths through
  its control flow graph (more than a fixed budget of searches can order), the
  remaining memory accesses are ordered flow-insensitively (more labels, never
  fewer); the report says when that happened.
* **Pointers**: a pointer's value and the memory it points to are kept apart;
  passing the pointer to a call, returning it or storing it passes both.
  Without *Propagate Through Addresses*, a load only gets the labels of the
  memory it reads.
* **Calls**: only calls the rules can write through (and calls to analyzed
  functions) write memory; any other call to unanalyzed code only labels its
  result (with `propagate`), unless *Unanalyzed Calls Write Through Pointers*
  is on. A run limited to one function (*Run Propagation from This Function*)
  analyzes only that function and its callees, so labels that its callers
  pass in are missing unless its parameters are sources. Indirect calls whose target Binary Ninja does not
  know count as calls to unanalyzed code; a sink rule of kind `indirect-call`
  or a manual sink can still check them. Switch tables (`MLIL_JUMP_TO`) are
  not checked by `indirect-jump` rules.
* **Implicit flows** (labels that influence only a branch condition) are not
  tracked, and sanitizers are not path-sensitive (a check on one branch does
  not clean the other).
* **Variables** are identified by function, Binary Ninja variable identity and
  SSA version; two different variables with the same name get distinct names
  (`name~2`).
* **Context merging**: beyond *Contexts per Function*, contexts share one
  merged summary, which can attribute labels from one caller to another.
* **Budgets**: when *Maximum Iterations* is reached, the reported labels are a
  subset of those of a complete run (nothing extra, some may be missing); when
  *Maximum Variables* or *Maximum Functions* leaves functions out, calls to
  them count as calls to unanalyzed code. The report lists every such cut. A
  cancelled run stores nothing and leaves the previous results in place.
* **Traces** show one path per label (there may be others), with at most 64
  steps. Only the first 5000 alerts of a run are traced, and at most 4 labels
  per alert; a run keeps at most 4000000 provenance records, and traces
  through label gains past that end early. The report says when any of this
  happened.
* At most 250000 labeled variables, 250000 annotations and 100000 alerts (the
  most severe ones) are kept per run, and the annotations of a run are kept
  within 24 MiB of stored text (later instructions are not annotated). Stored
  results larger than 48 MiB are reduced so they can be read back: traces
  first, then the stored list of labeled variables, and as a last resort the
  least severe alerts. The annotations are never dropped from the stored
  results, because they record what the run changed in the view. The report
  says when any of this happened.

## Exported JSON

*Export Alerts as JSON...* writes:

```json
{
  "format": "dataflow-labels-alerts",
  "version": 1,
  "binary": {"name": "server", "path": "/samples/server", "sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"},
  "rules": "built-in rules",
  "alerts": [
    {
      "site": {"function": "0x401000", "address": "0x401008", "callee": "0x403008", "callee_name": "system",
               "args": [[["buf", 1], ["<*buf#1 before 0x401008>", 0]]], "outputs": [], "memory_out": null},
      "function_name": "main",
      "rule": {"function": "system|popen", "params": [0], "severity": "critical", "labels": [], "name": "command execution"},
      "labels": [{"name": "network", "color": "red"}],
      "params": [{"index": 0, "labels": [{"name": "network", "color": "red"}]}],
      "trace": [
        {"label": "network", "truncated": false, "steps": [
          {"function": "0x401000", "address": "0x401004", "text": "recv argument 1 (source rule)"},
          {"function": "0x401000", "address": "0x401004", "text": "<*buf#1 after 0x401004>"},
          {"function": "0x401000", "address": null, "text": "<*buf#1 before 0x401008>"},
          {"function": "0x401000", "address": "0x401008", "text": "system argument 0"}
        ]}
      ]
    }
  ]
}
```

Addresses are hexadecimal strings; variables are `[name, SSA version]` pairs.
`binary` (the analyzed file and the SHA-256 of its bytes), `rules`,
`settings` (the analysis settings of the run, for example
`{"track_memory": false, "unknown_calls": "propagate", "max_contexts": 8}`),
`function_name` and `trace` describe the run and may be missing; call sites
may also have `writes` (the memory each argument points to after the call) and
`kind` (for pseudo sites: `indirect-call`, `indirect-jump`, `store-address`,
`load-address`).

## Prior art

Static taint analysis of binaries has a long history, and the projects below
did much of this work before Dataflow Labels existed. Many thanks to their
authors for sharing their tools openly:

- [Mole](https://github.com/cyber-defence-campus/mole) by Damian Pfammatter,
  Daniel Hulliger and Sergio Paganoni (Apache-2.0), published by the
  Cyber-Defence Campus of armasuisse S+T, is a Binary Ninja plugin that finds
  paths between user-defined source and sink functions by backward slicing of
  MLIL SSA variables, as the basis of a static taint analysis. It is the
  closest existing tool, and it offers path exploration features (path
  grouping, side-by-side comparison, call graphs, headless runs, AI-assisted
  path analysis) that this extension does not have.
- [Format String Finder](https://github.com/Vasco-jofra/format-string-finder-binja)
  by jofra (MIT) is a Binary Ninja plugin that traces where the format
  argument of printf-like functions comes from and reports format string
  vulnerabilities.
- [Instruction Slicer](https://github.com/c3r34lk1ll3r/Instruction_Slicer) by
  Andrea Ferraris (MIT) highlights forward and backward slices over MLIL in
  Binary Ninja.
- [Taint_Muggle](https://github.com/leehahoon/Taint_Muggle) by leehahoon (no
  license stated) tracks variables forward and backward over MLIL SSA in
  Binary Ninja, from user-specified source functions to calls such as
  `printf`.
- [cwe_checker](https://github.com/fkie-cad/cwe_checker) by Fraunhofer FKIE
  (LGPL-3.0) detects common bug classes (CWEs) in binaries with analyses that
  range from heuristics to abstract-interpretation-based data-flow analysis
  over Ghidra's P-Code.
- [BinAbsInspector](https://github.com/KeenSecurityLab/BinAbsInspector) by
  Tencent Keen Security Lab (GPL-3.0) is a static analyzer, based on abstract
  interpretation over Ghidra's P-Code, that scans binaries for
  vulnerabilities.
- [CTADL](https://github.com/sandialabs/ctadl) by Sandia National
  Laboratories (Apache-2.0) is a static taint analysis tool (Compositional
  Taint Analysis in DataLog) that finds data flow paths between
  user-designated sources and sinks in Java and Android programs and in
  Ghidra P-Code.
- [angr](https://github.com/angr/angr) by the angr project (BSD-2-Clause) is
  a binary analysis platform with static data-flow analyses such as reaching
  definitions and data dependence graphs.

No code from these projects is used; this implementation follows the public
Binary Ninja MLIL and Python API documentation, and its propagation is the
textbook worklist formulation of a forward data-flow analysis. The built-in
rules were written for this extension from the documented prototypes of the
library and system functions they name (C runtime, POSIX, Win32, OpenSSL and
others); they are not taken from the rule sets or configuration files of
these projects. Dataflow Labels
is a modest, independent helper that covers a part of what these tools do,
and it is not affiliated with or endorsed by these projects, their authors or
Vector 35.

## Development

```
python -m pytest tests/
```

The analysis (`dataflow_labels/core`) is plain Python without Binary Ninja
imports. Its tests include known-answer cases (glob matching checked against
the standard library's `fnmatch`, symbol decorations, golden reports, the
built-in rules' argument positions against a prototype table), seeded fuzzing
of every parser and of the engine with random SSA programs (checked against
graph reachability and against a separate naive fixpoint solver), and
round-trip tests of every file format. `python -m coverage run -m pytest`
followed by `python -m coverage report` measures core coverage (the configured
minimum is 90%). The Binary Ninja side (`bn_adapter.py`, `plugin.py`) is tested
against a fake of the Binary Ninja API in `tests/fake_binaryninja`, which
models the parts the plugin uses; the test suite does not run inside Binary
Ninja. `tests/test_api_conformance.py` compares that fake, and the calls the
plugin makes, with the Python API sources of a local Binary Ninja
installation (parsed, not imported) and is skipped when none is found.

| Environment variable | Effect |
| --- | --- |
| `BN_PYTHON_API` | Directory containing the `binaryninja` Python package to check the fake against (default: the usual install locations). |
| `DATAFLOW_LABELS_PERF=1` | Also run the opt-in performance test: the nesting check of a snapshot-sized (48 MiB) document is scanned in bounded windows. |

## License

`.github/workflows/release.yml` is the release workflow of Vector 35's
[sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license),
copied unmodified as that repository invites plugin authors to do. No other
third-party code or data is included.

MIT, see [LICENSE](LICENSE).
