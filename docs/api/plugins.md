# Plugin helpers

Public helpers for packages that register steps with `register_sclab_method`.

## Code generation

Import them from `sclab.dataset.processor.codegen`. A step's `to_code` may start
with plain `import x` / `from x import y` lines; they move to the top of the
generated script.

::: sclab.dataset.processor.codegen.call

---

::: sclab.dataset.processor.codegen.literal

---

::: sclab.dataset.processor.codegen.Name

---

::: sclab.dataset.processor.codegen.ADATA

---

## Unavailable steps

::: sclab.Missing

---

## Package versions

A step lists the packages whose versions its History entries and the generated
script's header record in its `packages` class attribute (a tuple of
distribution names). For a step defined in a package other than sclab, that
package's version is recorded too. The History entry has them under the
optional `"step_versions"` key.
