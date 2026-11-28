"""
Registro das regras de pontuação que dispararam em um analisador.

Cada regra soma/subtrai pontos de um score base e guarda o texto que explica o
porquê. Assim os achados mostrados ao usuário (no card e no resumo) saem
exatamente das mesmas regras e limiares que produziram o score, em vez de uma
segunda cópia dos limiares em app.py que podia divergir.
"""


class Signals:
    def __init__(self, base=50.0):
        self.base = float(base)
        self.items = []

    def add(self, delta, text):
        self.items.append((float(delta), text))

    @property
    def score(self):
        total = self.base + sum(d for d, _ in self.items)
        return int(round(min(max(total, 0), 100)))

    def _ranked(self):
        return sorted(self.items, key=lambda item: -abs(item[0]))

    def findings(self):
        """Textos para o card, do sinal mais forte para o mais fraco, com o peso."""
        out = []
        for delta, text in self._ranked():
            direction = 'indica IA' if delta > 0 else 'indica foto real'
            out.append(f"{text} [{delta:+.0f}, {direction}]")
        return out

    def as_details(self):
        """Lista estruturada (usada pelo resumo em app.py)."""
        return [{'delta': d, 'text': t} for d, t in self._ranked()]
