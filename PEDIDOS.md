# FEA3D — Pedidos de código

O código da FEA3D está dividido em 42 pedidos. Cada um cabe numa conversa e vem com testes que provam que funciona. Devem ser pedidos pela ordem das tabelas.

O progresso (coluna Estado) é marcado no documento online: https://claude.ai/artifact/GKiyXQyGDgc9yD4JdX1xqH
Especificação de referência: https://claude.ai/artifact/U3LjgpXbtCuxPDbXUYfycL

## Como pedir

Numa conversa do projeto "elementos finitos para impressão 3d", basta escrever o número: **"Pedido 07"**. O Claude procura o pedido neste plano, lê o código que já está na pasta FEA3D e faz só o que esse pedido diz.

- **Um pedido por conversa.** O plano e o código na pasta guardam o que foi feito entre conversas.
- **Pela ordem das tabelas.** A coluna "Depende de" diz o que tem de estar feito antes.
- **Pasta FEA3D ligada na app Claude.** Assim o Claude lê e escreve os ficheiros diretamente no Mac.
- **Testes.** O Claude corre os testes do núcleo de cálculo num ambiente Linux antes de entregar. Os pedidos de interface (4, 17, 18, 19 e 30) têm de ser corridos no Mac pelo Rafael, que diz o que vê.
- **Depois de cada pedido:** correr `pytest`, fazer commit no Git e mudar o Estado para Feito.
- **Pedido grande demais:** é dividido em partes (por exemplo 12a e 12b), o que é dito logo no início.

As tarefas sem código (decisões, SRS, bibliografia, ensaios e legal) não são pedidos: estão no ClickUp. No Claude Code, o pedido equivalente é `Lê PEDIDOS.md e faz o pedido 07.`

No calendário de 12 meses são 42 pedidos em cerca de 54 semanas, ou seja, um pouco menos de um por semana.

## Regras comuns a todos os pedidos

As marcadas como proposta são confirmadas ou alteradas no pedido 02.

- **Ambiente:** Python 3.13 do `ambiente/setup_mac.sh`. O código fica em `src/fea3d/` e os testes em `tests/`, com a mesma estrutura de pastas.
- **Núcleo sem interface:** o cálculo (`fea3d.core`) não importa Qt, para correr e ser testado sem abrir janelas.
- **Unidades (proposta):** internamente usa-se o sistema coerente mm, N, MPa, s e t (tonelada). A temperatura entra em °C e passa a K nos cálculos térmicos. O pint só é usado nas entradas e nas saídas.
- **Dados:** esquemas em pydantic v2 e ficheiros de projeto em YAML.
- **Qualidade:** cada pedido entrega testes e só conta como feito quando `ruff` e `pytest` passam sem erros.
- **Licenças:** usam-se apenas as bibliotecas da tabela da especificação. Nada com licença GPL fica ligado ao código; o CalculiX corre como programa externo.
- **Língua (proposta):** código e comentários em inglês. A interface tem EN e PT através de ficheiros de tradução, e as explicações para o Rafael são em português.
- **Entrega:** cada pedido termina com a lista dos ficheiros criados, o comando para correr e o que ficou de fora.

## Marcos

| Marco | Data | Fecha com o pedido |
| --- | --- | --- |
| MVP1 | 31 mar 2027 | 20 |
| MVP2 | 30 jun 2027 | 31 |
| Validação | 30 set 2027 | 38 |
| v1.0 | 30 nov 2027 | 42 |

## F0 · Fundação (nov–dez 2026)

Prepara o repositório e testa os dois maiores riscos técnicos: o solver ortotrópico e a seleção de faces na vista 3D.

| N.º | Pedido | Entrega e critério de feito | Depende de |
| --- | --- | --- | --- |
| 01 | Repositório e estrutura | `pyproject.toml` com `src/fea3d`, pastas core, compute e ui, ruff, pytest, CI no GitHub Actions (macOS arm64) e um teste que importa todas as bibliotecas. Feito quando o `pytest` passa no Mac e no CI. Precisa do Rafael: correr o `setup_mac.sh` e criar o repositório privado. | — |
| 02 | Unidades e esquemas de dados | Sistema de unidades interno e esquemas pydantic de projeto, material (com tipo de modelo), caso de carga e resultados, com leitura e escrita em YAML. Feito quando um projeto de exemplo grava e relê igual e unidades erradas são recusadas. | 01 |
| 03 | Protótipo 1: viga ortotrópica | Viga em consola com material ortotrópico em scikit-fem, comparada com a solução analítica em malhas cada vez mais finas. Feito quando o erro diminui com o refinamento. | 01 |
| 04 | Protótipo 2: vista 3D e seleção de faces | Janela PySide6 + PyVistaQt que abre um STL, seleciona faces com o rato e mostra a área e a normal. Feito quando funciona numa peça real. Precisa do Rafael: correr no Mac e dizer o que vê. | 01 |
| 05 | Inspetor de ficheiros do slicer | Comando que abre um .3mf ou .gcode.3mf, lista o conteúdo e a configuração e conta os marcadores de G-code. Feito quando confirma ;TYPE, ;WIDTH, ;HEIGHT e ;LAYER_CHANGE nos ficheiros da P2S. Precisa do Rafael: um .gcode.3mf e um 3MF de projeto. | 01 |

## F1 · MVP1 (jan–mar 2027)

Leva o projeto do 3MF aos resultados no nível N1. No fim desta fase, a app abre uma peça, aplica-lhe cargas e mostra onde e com que coeficiente de segurança falha.

| N.º | Pedido | Entrega e critério de feito | Depende de |
| --- | --- | --- | --- |
| 06 | Leitor de 3MF | Geometria (lib3mf, trimesh) e configuração resolvida (`project_settings.config`, `model_settings.config` e modificadores), convertidas nos esquemas do pedido 02. Feito quando lê os ficheiros da P2S sem perder dados. | 02, 05 |
| 07 | Validação e reparação de malha | Verifica se a malha é fechada, orienta as normais, repara auto-interseções e avisa quando a geometria muda. Feito com testes em malhas defeituosas. | 06 |
| 08 | Material ortotrópico e base de materiais | Matriz de rigidez 6×6 a partir das 9 constantes, verificação de estabilidade (matriz definida positiva), rotação para os eixos globais e base em YAML com PLA, PETG, ABS/ASA e TPU marcados como não calibrados. Feito com testes contra materiais isotrópicos e transversalmente isotrópicos. | 02 |
| 09 | Segmentação em regiões | Divide o sólido em paredes, topo/base e enchimento por offset, com o n.º de paredes, a largura do cordão e as camadas do 3MF. Feito quando as regiões de uma peça de teste coincidem com as do slicer. | 06, 07 |
| 10 | Malha de tetraedros e eixos locais | Malha com pytetwild, região de cada elemento e eixos 1-2-3 (cordão, transversal, Z). Feito quando a malha de uma peça real sai válida e os eixos se veem num ficheiro VTK. | 09 |
| 11 | Homogeneização RVE (1): um padrão | RVE periódico de um padrão de enchimento e C_eff em função da densidade. Feito quando os resultados ficam entre os limites de Voigt e Reuss. | 08 |
| 12 | Homogeneização RVE (2): cinco padrões | Tabelas de C_eff para 5 padrões e várias densidades, com interpolação e cache em disco. Feito quando a interpolação reproduz os pontos calculados. | 11 |
| 13 | Solver estático linear ortotrópico | Montagem com a matriz de cada elemento rodada para os seus eixos, cargas em faces (força ou pressão), apoios (encastrado e deslizante) e pyamg. Feito quando a viga do pedido 03 dá o mesmo resultado neste solver. | 08, 10 |
| 14 | Tsai-Wu, SF e pontos críticos | SF exato pelo Tsai-Wu, tensões nos eixos locais (σ33, τ13, τ23) e lista de pontos críticos. Feito com testes de estados de tensão de solução conhecida. | 13 |
| 15 | Verificação numérica | Viga, placa com furo e cilindro contra soluções analíticas, mais exportação para o CalculiX (.inp) e comparação quando o CalculiX está instalado. Feito com testes de regressão. | 13, 14 |
| 16 | Processo de cálculo separado | Executor dos cálculos fora da interface, com progresso, cancelamento e erros, testável sem Qt. Feito quando um cálculo longo é cancelado a meio sem deixar ficheiros pendurados. | 13 |
| 17 | Janela principal e idiomas | Janela com painéis acopláveis (QtAds), tema escuro inicial, preferências, EN e PT e unidades configuráveis. Precisa do Rafael: correr no Mac. | 02, 04 |
| 18 | Interface de cargas e apoios | Abrir um 3MF, ver a peça em 3D, definir apoios e cargas por face com valores e unidades, e lançar o cálculo. Precisa do Rafael: correr no Mac. | 06, 16, 17 |
| 19 | Interface de resultados | Mapas de SF, deslocamento e σ33, cortes, limiares, sondas por clique e lista de pontos críticos. Precisa do Rafael: correr no Mac. | 14, 18 |
| 20 | Comparador de orientações e marco MVP1 | A mesma análise em 6 orientações, com SF e deslocamento lado a lado, e um teste completo do 3MF aos resultados. Feito quando o MVP1 está completo. | 15, 19 |

## F2 · MVP2 (abr–jun 2027)

Acrescenta o G-code, o nível N2 e o motor de recomendação, e dá à interface o aspeto de um produto.

| N.º | Pedido | Entrega e critério de feito | Depende de |
| --- | --- | --- | --- |
| 21 | Leitor de G-code | Leitura por streaming das trajetórias com tipo de linha, largura, altura, temperaturas e ventoinha, em arrays numpy. Feito quando lê um G-code inteiro da P2S sem a memória disparar. | 05 |
| 22 | Perfis de impressora e filamento | Configuração resolvida dos perfis do Orca e do Bambu Studio, incluindo a herança entre perfis, para que funcione qualquer perfil. Feito com testes em perfis de sistema e de utilizador. | 06 |
| 23 | Voxelização do toolpath | Voxels com fração de material e orientação local do cordão. Feito quando a massa dos voxels coincide com a massa estimada pelo slicer. | 21 |
| 24 | Solver N2 (1): hexaedros por voxel | Montagem em hexaedros com a orientação de cada voxel. Feito quando, numa peça simples, os resultados batem certo com os do N1. | 13, 23 |
| 25 | Solver N2 (2): escala | Desempenho até cerca de 3 milhões de células: memória, pré-condicionador e medições no M3 Pro. Precisa do Rafael: correr o benchmark no Mac. | 24 |
| 26 | Vários casos de carga e parafusos | Vários casos de carga por projeto e ligações aparafusadas (RBE2, pré-carga e área de apoio). | 13, 18 |
| 27 | Motor de recomendação | Espaço de parâmetros, amostragem LHS em N1, superfície de resposta e otimização com SF ≥ alvo e deflexão ≤ admissível, confirmando as 2–3 melhores em N2. | 20, 24 |
| 28 | Exportação de 3MF | 3MF com o perfil e os modificadores recomendados. Feito quando abre no Orca e no Bambu Studio. Precisa do Rafael: abrir no slicer. | 06, 27 |
| 29 | Relatório PDF e exportação | Relatório (WeasyPrint + jinja2) com entradas, mapas, SF e hipóteses, e exportação em VTK e PNG. | 19 |
| 30 | Sistema de design no Qt | Tema final (QSS), tipografia Inter, ícones Lucide e polimento da interface. Precisa do Rafael: rever no Mac. | 17 |
| 31 | Regressão e CI; marco MVP2 | Testes de regressão numérica em todo o pipeline e CI completo. Feito quando o MVP2 está completo. | 21 a 30 |

## F3 · Térmico, calibração e validação (jul–set 2027)

Liga o modelo aos ensaios: bancada própria, constantes calibradas, efeito térmico na ligação entre camadas e SF em intervalo.

| N.º | Pedido | Entrega e critério de feito | Depende de |
| --- | --- | --- | --- |
| 32 | Firmware da bancada | ESP32 + HX711: leitura calibrada da célula de carga e envio dos dados por USB. Feito quando a leitura com massas conhecidas bate certo. Precisa do Rafael: montar a bancada. | — |
| 33 | Aquisição e análise de ensaios | Programa que regista força e deslocamento, grava CSV e calcula módulo, resistência e valor característico (média − k·σ). | 32 |
| 34 | Modelo térmico simplificado | Condução transitória com ativação de elementos ao ritmo do G-code, convecção e cama. Feito quando reproduz um caso de arrefecimento com solução conhecida. | 13, 23 |
| 35 | Cicatrização e ligação entre camadas | Grau de cicatrização χ a partir do histórico térmico (WLF ou Arrhenius), aplicado a E3 e à resistência em Z. | 08, 34 |
| 36 | Calibração de materiais | Base com média e desvio por constante, fatores de redução e assistente que importa os CSV do pedido 33. | 08, 17, 33 |
| 37 | Temperatura de serviço e humidade | E(T), σ(T) e efeito da humidade nos materiais. | 36 |
| 38 | SF em intervalo e validação | Propagação da incerteza para dar o SF em intervalo e relatório de previsto contra medido por material. Feito quando o marco de validação está completo. | 14, 36 |

## F4 · Produto e lançamento (out–nov 2027)

Transforma a app num produto que se instala, ativa e atualiza.

| N.º | Pedido | Entrega e critério de feito | Depende de |
| --- | --- | --- | --- |
| 39 | Empacotamento macOS | App empacotada com PyInstaller ou Nuitka, assinada e notarizada por scripts. Feito quando abre num Mac sem o ambiente de desenvolvimento. Precisa do Rafael: conta Apple Developer (paga). | 31 |
| 40 | Licenças e ativação | Chaves de licença e ativação com uso offline (Keygen) e feature flags para o modelo de preço. | 39 |
| 41 | Atualizações automáticas | Verificação e instalação de versões novas. | 39 |
| 42 | Correções do beta e v1.0 | Correções a partir do feedback do beta fechado. Feito quando sai a versão 1.0. | 40, 41 |
