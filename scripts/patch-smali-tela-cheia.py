#!/usr/bin/env python3
"""Aplica no smali do APK oficial a mudança do GameActivity.telaCheia() deste fork (Window.setDecorFitsSystemWindows(false)
e fundo preto no Android 11+), para a tela do jogo ocupar também a faixa da câmera frontal. Uso: patch-smali-tela-cheia.py <pasta do apktool d>"""
import pathlib, re, sys

raiz = pathlib.Path(sys.argv[1])
alvos = list(raiz.glob("smali*/com/luisxl/gowcollection/GameActivity.smali"))
if len(alvos) != 1:
    sys.exit(f"GameActivity.smali: achados {len(alvos)}")
arq = alvos[0]
s = arq.read_text()
if "setDecorFitsSystemWindows" in s:
    print("já tem setDecorFitsSystemWindows, nada a fazer")
    sys.exit(0)
m = re.search(r"(\.method private telaCheia\(\)V\n)(\s*\.(locals|registers) (\d+)\n)", s)
if not m:
    sys.exit("método telaCheia()V não achado")
tipo, n = m.group(3), int(m.group(4))
if tipo == "locals":
    novo = max(n, 2)
    cab = f"    .locals {novo}\n"
else:  # .registers conta também o p0
    novo = max(n, 3)
    cab = f"    .registers {novo}\n"
codigo = """
    sget v0, Landroid/os/Build$VERSION;->SDK_INT:I
    const/16 v1, 0x1e
    if-lt v0, v1, :fork_tela_cheia_fim
    invoke-virtual {p0}, Lcom/luisxl/gowcollection/GameActivity;->getWindow()Landroid/view/Window;
    move-result-object v0
    const/4 v1, 0x0
    invoke-virtual {v0, v1}, Landroid/view/Window;->setDecorFitsSystemWindows(Z)V
    invoke-virtual {v0}, Landroid/view/Window;->getDecorView()Landroid/view/View;
    move-result-object v0
    const/high16 v1, -0x1000000
    invoke-virtual {v0, v1}, Landroid/view/View;->setBackgroundColor(I)V
    :fork_tela_cheia_fim
"""
s = s[: m.start(2)] + cab + codigo + s[m.end(2):]
arq.write_text(s)
print(f"telaCheia() remendado em {arq} ({tipo} {n} -> {novo})")
