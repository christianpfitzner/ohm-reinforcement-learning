# Build the handout: make (latexmk -pdf). TikZ figures in figures/, no external graphics.
LATEXMK := latexmk

rl.pdf: rl.tex $(wildcard figures/*.tikz figures/*.txt)
	$(LATEXMK) -pdf -interaction=nonstopmode rl.tex

.PHONY: log clean

log:
	@grep -nE "^!|Overfull \\\\hbox \(([1-9][0-9]|[0-9]+[0-9])pt|Undefined control|LaTeX Warning: (Reference|Citation)" rl.log || echo "log clean"

clean:
	-$(LATEXMK) -c rl.tex >/dev/null 2>&1
