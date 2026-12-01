# Simulação de utilizadores reais

Agentes de IA (Claude) usam o FEA3D como pessoas diferentes o usariam: uma maker sem
experiência, um reformado com pouca literacia digital, uma engenheira que só usa o teclado
com zoom de 150 %, e outros. Cada execução junta uma **persona** e uma **tarefa**. No fim
fica-se a saber quem conseguiu, onde se atrapalhou e porquê.

## Como funciona

O FEA3D é uma app de computador (PySide6 + VTK), não uma página web. Por isso Playwright,
browser-use, Stagehand, Maestro e Appium não servem. Em vez disso:

- **Um processo por execução.** Cada execução arranca a app no seu próprio processo, com
  menus e diálogos do Qt (não os nativos do macOS), para o agente os conseguir ver e usar.
- **O que o agente vê.** Em cada passo recebe a árvore de acessibilidade do Qt (papel,
  nome, estado e posição de cada controlo) e uma captura de ecrã com números por cima
  dos controlos. A vista 3D aparece com uma grelha de coordenadas.
- **O que o agente faz.** Responde com uma ação: clicar, escrever, uma tecla, rodar a roda,
  arrastar, esperar, concluir ou desistir. A ação entra na app como eventos reais de rato e
  teclado, como os de uma pessoa, e não como chamadas a funções.
- **Como se decide o sucesso.** O sucesso verifica-se no estado da app e nos ficheiros
  (`checks.py`), não pela opinião do agente. Um "concluí" que não cumpre os critérios conta
  como **falha**.

Cada passo é um pedido independente ao modelo: o sistema leva a persona e a tarefa (fica
em cache), e a mensagem leva o histórico resumido, a lista de controlos e a captura.

### Isolamento (nunca "produção")

Cada execução tem a sua pasta `sandbox/`:

- dados do utilizador em `FEA3D_USER_DATA`;
- cache em `FEA3D_CACHE`;
- preferências num `.ini` próprio;
- os ficheiros de teste copiados para `sandbox/projetos/`.

A execução **recusa arrancar** se fosse usar a pasta real
`~/Library/Application Support/FEA3D`.

A rede fica bloqueada. Só `api.anthropic.com` passa. As tentativas de ligar ao Keygen, ao
feed de atualizações ou ao envio de feedback ficam registadas como "rede bloqueada".

## Instalação

```bash
~/.venvs/fea3d/bin/pip install -r simulation/requirements.txt
```

```bash
cp simulation/.env.example simulation/.env
```

Põe a tua chave da API em `simulation/.env` (`ANTHROPIC_API_KEY=...`). O `.env` e a pasta
`runs/` estão no `simulation/.gitignore`: nunca vão para o Git.

Ficheiros de teste usados pelas tarefas:

- `caixa_simples.3mf`: gerado na hora (a caixa de 20 × 10 × 5 mm dos testes);
- `travel_case.3mf` e `travel_case_plate_1.gcode.3mf`: vêm de `amostras/`, que está fora do Git.

## Utilização

Tudo a partir da raiz do projeto:

```bash
~/.venvs/fea3d/bin/python -m simulation.run --listar
```

```bash
~/.venvs/fea3d/bin/python -m simulation.run --personas joana_maker --tarefas fluxo_completo
```

```bash
~/.venvs/fea3d/bin/python -m simulation.run --avaliar
```

```bash
~/.venvs/fea3d/bin/python -m simulation.run --personas manuel_reformado,sofia_teclado --tarefas fluxo_completo,ler_fator_seguranca --repeticoes 3 --avaliar
```

| Opção | O que faz |
| --- | --- |
| `--personas a,b` / `--tarefas x,y` | escolhe quais correm (por omissão, todas) |
| `--repeticoes N` | corre cada par N vezes (os agentes não fazem sempre o mesmo) |
| `--paralelo N` | quantas execuções correm ao mesmo tempo (ver o aviso abaixo) |
| `--repeticao` | sem LLM: segue `replays/<tarefa>.json` (custa zero e testa o sistema) |
| `--avaliar` | no fim, gera `report.md` |

O relatório também se gera à parte:

```bash
~/.venvs/fea3d/bin/python -m simulation.evaluate --ultima
```

**Aviso sobre `--paralelo`:** as janelas aparecem no ecrã (a vista 3D precisa de OpenGL e
não desenha fora do ecrã). Com várias execuções ao mesmo tempo, os menus abertos fecham-se
quando outra janela ganha o foco, como numa app real. Isso gera falsos problemas. Usa
`--paralelo 1` (por omissão) para resultados fiáveis, e não uses o rato no ecrã enquanto
corre.

## O que fica registado

`runs/<data-hora>/<persona>_<tarefa>/`:

- **`passos.jsonl`**, um passo por linha, com:
  - a ação e o alvo;
  - o pensamento da persona e quão confusa estava (0 a 3);
  - o texto do ecrã;
  - os erros de consola desse passo (exceções Python, avisos do Qt, logging);
  - os pedidos de rede bloqueados;
  - o estado de cada critério;
  - os tokens e a latência do LLM.
- **`passo_NN.png`** (o ecrã) e **`passo_NN_marcas.png`** (o que o agente viu).
- **`resultado.json`**, com:
  - o resultado (`sucesso`, `falha`, `desistencia`, `limite` ou um `erro_*`) e o motivo;
  - o número de passos, o tempo e os tokens;
  - os controlos sem nome acessível que apareceram.
- **`consola.json`** e **`processo.log`**.

O `report.md` da série junta:

- a taxa de sucesso por tarefa e por persona, e a matriz persona × tarefa;
- os pontos de fricção por gravidade e as sugestões de UX com o componente (estas duas
  partes vêm do LLM);
- os erros técnicos;
- a lista de controlos sem nome acessível;
- os tokens gastos.

## Limites e custos

| Limite | Onde | Por omissão |
| --- | --- | --- |
| Paciência (passos que não são "esperar") | `limite_passos` da persona | 15–40 |
| Espera máxima por um cálculo | `espera_max_s` da persona | 60–600 s |
| Tempo por execução | `SIM_MAX_SECONDS` / `limite_tempo_s` da tarefa | 20 min |
| Tokens de entrada por execução | `SIM_MAX_INPUT_TOKENS` | 400 000 |
| Modelo dos passos / esforço | `SIM_AGENT_MODEL` / `SIM_AGENT_EFFORT` | `claude-opus-5-5` / `low` |
| Modelo da avaliação | `SIM_EVAL_MODEL` | `claude-opus-5-5` |

Cada passo envia uma captura (cerca de 1 300 × 800 px) e a lista de controlos, uns poucos
milhares de tokens. Uma execução de 20 passos fica tipicamente entre 100 e 200 mil tokens
de entrada. A tabela "Tokens dos agentes" do relatório mostra o valor real.

Os pedidos usam `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`): se o
modelo recusar um passo, a API tenta outro modelo no mesmo pedido.

## Acrescentar personas, tarefas e repetições

- **`personas.json`**:
  - `comportamentos` são as instruções "humanas" que o agente segue;
  - `acessibilidade: "so_teclado"` recusa qualquer ação de rato;
  - `dispositivo.janela` e `dispositivo.escala` dão o tamanho da janela e o zoom
    (`QT_SCALE_FACTOR`).
- **`tasks.json`**:
  - `objetivo` é o pedido em linguagem natural;
  - `ficheiros` são os ficheiros que se copiam para a sandbox;
  - `inicio` é o estado preparado antes de o agente começar (`projeto`, `peca`,
    `condicoes`, `calcular`, `primeira_vez`);
  - `criterios` são os critérios de sucesso, com os tipos que estão em `checks.py`.
- **`replays/<tarefa>.json`**:
  - passos sem LLM, com os alvos pelo nome do controlo (`nome`, `papel`) ou por uma face
    da peça (`face: [nx, ny, nz]`);
  - `{"acao": "esperar", "ate": "resultados"}` espera pelo cálculo;
  - servem de teste de regressão da interface e são a base da fase 2 (carga).

## Artefactos conhecidos da simulação

Estes não são problemas da app:

- O diálogo Abrir/Guardar é o do Qt, em inglês. Na app real é o do macOS.
- A barra de menus aparece dentro da janela, não no topo do ecrã.
- As teclas chegam à janela da frente mesmo quando a app não é a ativa no macOS.
