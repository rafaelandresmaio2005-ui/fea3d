"""Simulação de utilizadores reais do FEA3D com agentes de IA.

Cada execução arranca a app num processo próprio, com dados isolados numa pasta
temporária, e um agente (Claude) usa-a como a persona escolhida usaria: vê a árvore de
acessibilidade do Qt e uma captura de ecrã, e responde com cliques, teclas e texto.
Ver README.md.
"""
