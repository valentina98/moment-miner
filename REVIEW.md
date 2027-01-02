# Review instructions

Besides bugs, check the structure of the change. Read the code around it before answering:

- **Place:** does each new piece of code sit in the module that already does this kind of work, and at the right layer? Code that several callers need belongs below them, not in one of them.
- **Repetition:** does the change write again what the repository or a library it already uses can do? Name the existing function with its file and line.
- **Size:** is there an option, class, wrapper or fallback that nothing in this change needs? Say what would be left without it.

Report a structure finding only when you can name the better place, the existing code or the simpler version. It is a nit, unless the structure already causes a wrong result.
