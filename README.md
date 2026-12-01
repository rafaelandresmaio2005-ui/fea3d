# FEA3D

App de análise por elementos finitos de peças FDM, ligada ao Orca Slicer e ao Bambu Studio. "FEA3D" é o nome de trabalho. O código é escrito pedido a pedido, pela ordem de `PEDIDOS.md`.

A versão de referência da especificação é a online, editável: https://claude.ai/artifact/U3LjgpXbtCuxPDbXUYfycL

| Pasta ou ficheiro | Conteúdo |
| --- | --- |
| `PEDIDOS.md` | O código dividido em 42 pedidos, para pedir um de cada vez (o progresso marca-se no documento online: https://claude.ai/artifact/GKiyXQyGDgc9yD4JdX1xqH) |
| `especificacao/` | Cópia da especificação de 17 nov. 2026, em Markdown |
| `clickup/` | 6 CSV para importar no ClickUp (um por lista) e o script `gerar_csv.py` que os gera |
| `ambiente/` | `setup_mac.sh` e `requirements.in` da stack PySide6 |
| `src/fea3d/` | Código: `core` (cálculo, sem Qt), `compute` (processo de cálculo, sem Qt) e `ui` (PySide6) |
| `tests/` | Testes `pytest`, com a mesma estrutura de pastas de `src/fea3d/` |
| `amostras/` | Ficheiros reais do slicer para testes locais; fora do Git, porque são modelos de terceiros |
| `examples/` | Projeto de exemplo em YAML (`bracket_project.yaml`, usado pelos testes) e uma placa com furo em STL para o seletor de faces |
| `pyproject.toml` | Pacote, dependências e configuração do ruff e do pytest |
| `.github/workflows/ci.yml` | CI no GitHub Actions: instala com `setup_mac.sh` e corre ruff e pytest em macOS arm64 |
| `LICENSE` | GNU AGPL-3.0 (ver abaixo) |

**Licença:** o FEA3D é software livre, sob a [GNU Affero General Public License v3.0 ou posterior](LICENSE). Pode ser usado, estudado, alterado e distribuído; quem distribuir uma versão alterada, ou a oferecer como serviço pela rede, tem de publicar o código dela sob a mesma licença. As licenças comerciais (Keygen, pedido 40) continuam possíveis: o autor pode também licenciar o código noutros termos (licença dupla). Os ícones Lucide (ISC) e o tipo de letra Inter (SIL OFL) mantêm as suas licenças, junto aos ficheiros.

## Mudanças desde a cópia da especificação

- **Plano:** escolhida a opção B, manter o calendário de 12 meses (nov. 2026 a nov. 2027).
- **Tarefas:** passam para o "Rafael Andrés Maio workspace", importadas a partir dos CSV; já não ficam no workspace do Nexus.
- **Tarefas renomeadas:** 6 tarefas passaram de Tauri/FastAPI/sidecar para a stack PySide6, e a internacionalização passou da F2 para a F1.
- **Instalação:** `setup_mac.sh` refeito para PySide6 + PyVistaQt + PySide6-QtAds, sem Node, Rust nem Tauri.
- **Marcadores do G-code (pedido 05):** o Bambu Studio 02.08.04 numa P2S não escreve `;TYPE`, `;WIDTH`, `;HEIGHT` nem `;LAYER_CHANGE` (nomes do Orca/PrusaSlicer). Escreve `; FEATURE:`, `; LINE_WIDTH:`, `; LAYER_HEIGHT:`, `; CHANGE_LAYER` e `; Z_HEIGHT:`, e repete `; LAYER_HEIGHT` dentro da camada (ironing, pontes). O leitor aceita os dois dialetos. Ver `fea3d-inspect ficheiro.gcode.3mf`.
- **Leitor de 3MF (pedido 06):**
  - O `.gcode.3mf` da Bambu não traz a geometria, por isso a peça tem de vir do 3MF de projeto.
  - Na P2S, parte da configuração está guardada uma vez por variante de bico ("Direct Drive Standard", "High Flow"...). Por exemplo, `outer_wall_speed = [200, 500, 500]`, e as temperaturas têm 18 valores para 6 filamentos. O leitor escolhe a variante ativa e dá os mesmos valores que o bloco de configuração do G-code.
  - O `print_speed` do esquema é a velocidade da parede exterior.
  - Ainda não se aplicam os modificadores por intervalo de altura nem a altura de camada variável. Quando um ficheiro os tem, o leitor avisa.
  - Ver `fea3d-3mf projeto.3mf`.

- **Validação e reparação de malha (pedido 07):**
  - `fea3d-mesh peça.stl` diz se a malha é um sólido válido: fechada, com as normais para fora, sem triângulos que se cruzem nem triângulos degenerados ou repetidos. Também aceita um 3MF (`--object` escolhe o objeto).
  - `fea3d-mesh peça.stl --repair corrigida.stl` repara pela ordem:
    1. tira triângulos repetidos e paredes de espessura zero;
    2. separa superfícies que se tocam numa aresta;
    3. orienta as normais (as cavidades ficam cavidades);
    4. tapa buracos;
    5. junta corpos que se sobrepõem ou tocam (manifold3d);
    6. em último caso, reconstrói a superfície com o fTetWild.
  - Quando a superfície muda (buracos tapados, reconstrução), mede a maior distância à original e avisa. Os outros passos não a mudam.
  - O defeito do `x_frame_SW_right.stl` eram 2 pares de triângulos iguais com orientação oposta, uma parede sem espessura. Depois da reparação fica um sólido de 41 231,6 mm³, sem a superfície mexer.
  - O fTetWild corre num processo à parte, porque já rebentou uma vez (segmentation fault). Não é determinístico: a malha reconstruída muda de execução para execução, sempre dentro da tolerância.

- **Materiais (pedido 08):**
  - `fea3d.core.materials.elasticity` monta a matriz de rigidez 6×6 a partir das 9 constantes. Recusa constantes que não dão uma matriz definida positiva e explica porquê. Roda a matriz para os eixos globais, um elemento ou muitos de uma vez.
  - Convenção: ordem de Voigt (11, 22, 33, 23, 13, 12) com distorções de engenharia. Eixos locais 1 = cordão, 2 = transversal na camada, 3 = Z.
  - A base está em `src/fea3d/core/materials/data/materials.yaml`, com PLA, PETG, ABS, ASA e TPU 95A, todos **não calibrados**. Os valores são indicativos, só para a app funcionar até haver ensaios.
  - Um ficheiro do utilizador com o mesmo `id` substitui o material da base.
  - `fea3d-materials [meu.yaml]` lista a base e verifica os ficheiros do utilizador.
  - A viga do pedido 03 passou a usar este módulo.

- **Regiões (pedido 09):**
  - `fea3d.core.geometry.regions` divide a peça em paredes, topo/base (sólido) e enchimento, camada a camada, como o slicer. Usa o n.º de paredes, as larguras de linha, as camadas de topo e base (e a espessura mínima das cascas), "uma parede no topo" e a área mínima de enchimento do 3MF.
  - `fea3d-regions projeto.3mf --gcode placa.gcode.3mf` mostra o volume de cada região e compara com o G-code do slicer.
  - Na peça Q-tip Case da P2S, as regiões coincidem com 98,7 % do comprimento extrudido: paredes 99,0 %, sólido 98,4 %, enchimento 98,9 %.
  - Para lá chegar, as superfícies de topo e base alargam 1 mm para dentro do enchimento, como fazem os slicers. Este valor foi ajustado nesta peça e falta confirmá-lo noutra.
  - Ainda não aplica: modificadores, intervalos de altura, altura de camada variável, o sólido extra de "ensure vertical shell thickness" e as larguras variáveis das paredes Arachne.

- **Malha de tetraedros (pedido 10):**
  - `fea3d-tetmesh projeto.3mf --object N --size 2 -o peça.vtu --picture corte.png` faz a malha com o fTetWild, num processo à parte. Se ele rebentar, tenta outra vez e depois tenta sem otimização.
  - Cada elemento guarda a região (a que tem mais dos seus 5 pontos de amostra) e a fração de parede, sólido e enchimento.
  - Guarda também os eixos 1-2-3:
    - 3 = Z;
    - 1 = direção do cordão: ao longo do contorno nas paredes; a 45° e 135° alternados por camada no sólido (confirmado no G-code da P2S); a direção do padrão no enchimento.
  - Num elemento sólido com 2 ou mais camadas de altura (o habitual com elementos de 2 mm) há linhas a 45° e a 135° em partes iguais. Por isso fica marcado como "cruzado" (`cross_ply`), com o eixo 1 a 45°. A rigidez dele vai ser a média das duas orientações, aplicada na homogeneização.
  - A imagem `--picture` mostra no sólido a direção da camada impressa à altura do corte, como a pré-visualização do slicer (por exemplo, a z = 2,5 mm 45° e a z = 2,7 mm 135°). O cálculo continua a usar a média nos elementos cruzados.
  - **Decisão (19 nov. 2026):** uma malha que segue as camadas, com elementos da altura de uma camada e cada um com a direção real, fica para o nível N2: voxelização do G-code e solver por voxel (pedidos 23–24).
  - O ficheiro VTK tem estes dados por elemento. No ParaView: Cell Centers, depois Glyph com `axis_1`. A imagem `--picture` mostra um corte horizontal com as direções.
  - Peça real (Q-tip Case, elementos de 2 mm): 62 mil tetraedros em cerca de 30 s, volume a −0,1 % do da peça, qualidade mínima 0,39.
  - Com elementos maiores do que as paredes e cascas, 66 % dos elementos misturam regiões. As frações ficam guardadas para a homogeneização (pedidos 11–12).

- **Homogeneização do enchimento (pedido 11):**
  - `fea3d.core.homogenization` calcula a rigidez efetiva (C_eff) de um padrão de enchimento num RVE periódico de voxels. Usa elementos finitos hexaédricos, condições periódicas e os 6 casos de deformação, e resolve com o pyamg.
  - O solver dá a solução exata num laminado (fórmula de Backus) e num bloco maciço.
  - Padrão gyroid: a superfície do gyroid percorrida camada a camada com a largura da linha, até dar a densidade pedida.
  - Material sólido: o do cordão, com a média sobre todas as direções no plano da camada, porque o gyroid tem linhas em todas as direções.
  - A resolução escolhe-se sozinha (de 32 a 96 voxels), para haver cerca de 4 voxels na espessura da linha.
  - (Pedido 12 substituiu este comando; ver abaixo.) Em PLA: Ex/Es = 0,020 a 10 %, 0,078 a 30 % e 0,19 a 50 % (ajuste Ex/Es ≈ 0,46·ρ^1,39). Tudo dentro dos limites de Voigt e Reuss.

- **Tabelas de enchimento (pedido 12):**
  - Os cinco padrões são **gyroid**, **grid**, **triangles**, **cubic** e **rectilinear**. Os nomes do Bambu Studio e do Orca correspondem-lhes. Alguns são aproximados, com aviso: o **crosshatch** do ficheiro de amostra conta como rectilinear, e o adaptive cubic como cubic. Padrões sem RVE (lightning, honeycomb…) ficam para a alternativa Gibson-Ashby.
  - Em cada família de linhas, a rigidez do cordão é rodada para a direção dessa linha. No gyroid, que muda de direção a toda a hora, usa-se a média no plano.
  - As tabelas cobrem 5 a 80 % de densidade.
  - A interpolação é log-euclidiana: PCHIP sobre o logaritmo da matriz, em função de log(densidade). Passa exatamente pelos pontos calculados (erro de 10⁻¹⁴), mantém as matrizes definidas positivas e segue leis de potência.
  - Fora da tabela, a interpolação extrapola e avisa.
  - Cada resultado fica em cache em `~/Library/Caches/FEA3D` (ou na pasta de `FEA3D_CACHE`), por padrão, densidade, resolução e material.
  - `fea3d-rve --material pla --pattern all` faz ou lê as tabelas. Da primeira vez demora cerca de 10 min; com a cache, menos de 1 s.
  - Resultados em PLA:
    - Todos os pontos ficam dentro dos limites de Voigt e Reuss.
    - Ao tirar um ponto e recalculá-lo pelos vizinhos, o erro é de 0,2–2,6 % em média.
    - O grid quase não resiste ao corte no plano.
    - O rectilinear é fraco em Z e ao corte entre camadas.
    - No triangles, Ex e Ey diferem até ~7 % por causa da escada de voxels das linhas a 60°.

- **Solver estático (pedido 13):**
  - `fea3d.core.solver.static` resolve a peça com tetraedros quadráticos (P2), com uma matriz de rigidez 6×6 por elemento, já rodada para os eixos do cordão. A montagem é feita de uma vez com o numpy: 55 mil elementos em cerca de 2 s.
  - **Cargas:** força total, repartida pela área, ou pressão normal.
  - **Apoios:** encastrado, ou deslizante (só a componente normal presa em cada nó, o que também serve para faces curvas e inclinadas).
  - Antes de resolver, verifica se os apoios deixam a peça livre de se mover, e diz quais os movimentos livres.
  - Resolve com o pyamg (gradiente conjugado com os 6 movimentos de corpo rígido); os sistemas pequenos resolvem-se diretamente.
  - `fea3d.core.solver.model` dá a cada elemento o seu material:
    - paredes: o cordão;
    - sólido cruzado: a média do cordão a 0° e 90°;
    - enchimento: a tabela do pedido 12.
  - Liga também as faces escolhidas na superfície da peça às faces da malha, e converte os casos de carga do projeto.
  - **Critério:** a viga do pedido 03 dá o mesmo resultado neste solver, com diferenças de 10⁻¹³ a 10⁻¹⁰ em P1 e P2. Ver `python -m fea3d.core.verification.cantilever`.
  - Peça real (Q-tip Case, ABS, crosshatch a 5 %, base encastrada e 20 N no rebordo): 167 mil incógnitas em 12 s, com equilíbrio a 10⁻¹⁴.
  - Por agora, cada elemento usa o material da sua região maioritária. As frações de região ainda não entram.

- **Tsai-Wu e coeficiente de segurança (pedido 14):**
  - `fea3d.core.failure.tsai_wu` calcula o SF exato, `2/(b+√(b²+4a))`, com as tensões nos eixos do cordão: σ33, τ13 e τ23 dizem o risco de delaminação.
  - A fórmula da especificação, `2a/(−b+√(b²+4a))`, dá 1/SF. **A corrigir no documento online.**
  - Nas paredes e no sólido usam-se as resistências do cordão; as de Z (Zt, R, S) vão vezes o fator de ligação entre camadas. Os elementos cruzados ficam com o pior das duas camadas.
  - No enchimento, as resistências do cordão vão vezes a razão de rigidez enchimento/cordão em cada direção (primeira aproximação, até haver provetes de enchimento).
  - O SF dá-se como intervalo: ±30 % para materiais não calibrados, ±10 % para os calibrados.
  - Os pontos críticos são os SF mais baixos, afastados entre si, com a componente que governa a falha.

- **Verificação numérica (pedido 15):** `python -m fea3d.core.verification` compara com soluções analíticas:

  | Caso | Erro |
  | --- | --- |
  | Viga ortotrópica (Timoshenko) | 0,85 %, o efeito do encastramento 3D |
  | Placa com furo (Heywood) | 1,6 % |
  | Cilindro grosso (Lamé), tensão | 0,3 % |
  | Cilindro grosso (Lamé), deslocamento | 0,16 % |

  - As malhas da verificação são feitas com o gmsh, que é usado só aqui.
  - `fea3d.core.verification.calculix` exporta o modelo para o CalculiX (`.inp`, C3D10, material ANISO, apoios, as mesmas forças nodais) e compara os deslocamentos quando o `ccx` está no PATH ou em `FEA3D_CCX`. O Homebrew não tem o CalculiX.

- **Processo de cálculo (pedido 16):** `fea3d.compute` corre a análise N1 toda fora da interface e sem Qt:
  - etapas: 3MF → orientação → regiões → malha → enchimento → solver → Tsai-Wu → `results.yaml` e `fields.vtu`;
  - o progresso chega em linhas JSON;
  - cancelar termina também os processos do fTetWild e apaga a pasta de trabalho, porque os resultados só vão para o destino no fim;
  - na Q-tip Case a análise completa leva 37 s.

- **Janela principal (pedido 17):** arranca com `fea3d [projeto.3mf]`.
  - Painéis acopláveis (QtAds): vista 3D ao centro; Projeto, Propriedades e Registo à volta. Podem ser movidos, empilhados, soltos ou fechados, e a disposição fica guardada.
  - Tema escuro por omissão, com opção de tema claro.
  - Preferências (⌘,): idioma (sistema, EN ou PT), separador decimal à parte, e unidades de comprimento, força, tensão e temperatura.
  - As traduções estão em `src/fea3d/ui/translations/fea3d_pt.ts`, editável no Qt Linguist (`pyside6-linguist`), sem passo de compilação.
  - Os ícones são desenhos próprios (`src/fea3d/ui/icons.py`); ver "Aspeto ao estilo dos slicers" abaixo.
  - **Falta o Rafael correr a app no Mac e dizer o que vê.**

- **Cargas e apoios (pedido 18; a forma de os definir mudou a 24 nov. 2026, ver abaixo):** no painel "Caso de carga" da janela:
  - um clique numa face da peça seleciona-a toda; Shift+clique junta ou tira faces;
  - as faces selecionadas viram apoio encastrado ou deslizante, força (3 componentes) ou pressão, nas unidades das preferências; na peça, os apoios ficam a azul e as cargas a vermelho;
  - escolhe-se o material e o tamanho dos elementos;
  - "Calcular" lança o processo do pedido 16, com barra de progresso e "Cancelar";
  - os resultados ficam em `<projeto> FEA3D/<data-hora>/`, ao lado do 3MF.
  - **Falta o Rafael correr no Mac e dizer o que vê.**

- **Resultados (pedido 19):** quando o cálculo acaba, abre o painel "Resultados", que mostra:
  - um resumo: SF em intervalo, deslocamento máximo, von Mises máximo e avisos;
  - mapas de SF (Tsai-Wu, vermelho = baixo), deslocamento, von Mises, σ33, τ13 e τ23, sobre a forma deformada se se quiser (com fator de escala);
  - um corte por X, Y ou Z, com a posição ajustável;
  - um limiar: só os elementos abaixo de um SF, ou acima de uma tensão;
  - sondas: um clique num elemento mostra os seus valores;
  - a lista de pontos críticos, que um clique marca na peça;
  - um botão para voltar ao caso de carga.
  - **Falta o Rafael correr no Mac e dizer o que vê.**

- **Comparador de orientações e MVP1 (pedido 20):**
  - No painel do caso de carga, "Comparar 6 orientações" corre a mesma análise com cada face da peça para baixo.
  - As cargas acompanham a peça. As camadas, as paredes e o enchimento mudam com a orientação.
  - Corre pelo processo de cálculo, com um só progresso e "Cancelar".
  - No fim abre uma tabela lado a lado com o SF (intervalo), o deslocamento máximo e o modo de falha; a melhor orientação fica a negrito. Um duplo clique abre os mapas dessa orientação.
  - Os suportes que o slicer acrescentaria a saliências não entram na análise.
  - Na Q-tip Case (ABS, base encastrada, 20 N no rebordo; 3,6 min), o SF nominal foi:

    | Orientação | SF |
    | --- | --- |
    | ao contrário | 25,4 |
    | como impressa | 37,5 |
    | frente para baixo | 37,7 |
    | trás para baixo | 40,3 |
    | lado direito para baixo | 42,0 |
    | lado esquerdo para baixo | 53,1 |

  - O teste `test_mvp1_from_the_3mf_to_six_results` vai do 3MF aos resultados das 6 orientações pelos processos de cálculo.
  - **O MVP1 está completo do lado do código; falta o Rafael experimentar a app no Mac (pedidos 17 a 20).**

- **Tutorial (pedido do Rafael, 20 nov. 2026):**
  - Um cartão na janela diz o que fazer, e um contorno laranja marca onde.
  - Avança sozinho quando o passo é feito: abrir o 3MF, escolher a peça, rodar a vista, selecionar faces, apoio, força, calcular, ler os resultados e comparar orientações. "Seguinte" salta um passo.
  - Aparece na primeira vez que a app abre, e depois em Ajuda › Tutorial.

- **Aspeto ao estilo dos slicers (pedido do Rafael, 23 nov. 2026):**
  - Cores, tamanhos e disposição inspirados no Orca Slicer e no Bambu Studio: índigo para o que está ativo (era verde-azulado; mudado a pedido do Rafael a 28 nov. 2026), laranja para a seleção, painéis brancos (claro) ou carvão (escuro).
  - Barra de topo escura com abrir, preferências, os separadores **Preparar / Resultados** e o botão **Calcular** arredondado à direita.
  - Vista 3D com a peça sobre uma placa de impressão (grelha de 10 mm, eixos X/Y/Z no canto) e uma barra de vistas: isométrica, cima, frente, lado, enquadrar e limpar a seleção.
  - Só o aspeto é inspirado no Orca: nenhum código nem ícone dele (AGPL) foi copiado.

- **Apoios e cargas ao estilo do Fusion 360 (pedido do Rafael, 24 nov. 2026):**
  - Na barra de cima, **Apoios ▾** (Encastrado, Deslizante) e **Cargas ▾** (Força, Pressão) abrem um diálogo sobre a vista 3D: primeiro as faces (clicar na peça; as já escolhidas entram logo), depois os valores, e **OK** ou **Cancelar** (Esc e Enter também).
  - Encastrado: escolhe-se que deslocamentos ficam presos (Ux, Uy, Uz; os três encastram). Os solvers N1 e N2 e a comparação de orientações respeitam os eixos.
  - Força: **normal às faces** (empurra para dentro; **Inverter** puxa) ou um vetor **x, y, z**, e o valor. Pressão: valor normal às faces.
  - Na peça: setas vermelhas com o valor nas cargas, cones azuis nos encastrados e roletes nos deslizantes; enquanto o diálogo está aberto mostra-se a pré-visualização.
  - O painel **Estudo** tem a árvore Material, Apoios, Cargas: duplo clique volta a abrir o diálogo; o botão direito tem Editar, Suprimir e Apagar. Por baixo diz o que falta para calcular ("Falta um apoio", "Força 1 é zero") ou "Pronto para calcular".
  - Só a forma de trabalhar segue o Fusion 360; o aspeto e os ícones são do FEA3D.

- **Disposição dos slicers, a partir do guia do Orca e do Bambu Studio (pedido do Rafael, 24 nov. 2026):**
  - Separador **Início** antes de Preparar e Resultados, com Abrir 3MF, Tutorial e os projetos recentes (também em Ficheiro › Projetos recentes). A app abre no Início.
  - Menus Ficheiro, Editar, Vista e Ajuda com os atalhos dos slicers: **0–6** vistas (iso, cima, baixo, frente, trás, esquerda, direita), **Z** enquadrar, **Tab** alterna Preparar e Resultados (a partir da vista 3D), **Espaço** abre os comandos rápidos (procura comandos e parâmetros), **Shift+?** a lista de atalhos, **⌘F** procurar parâmetro, **⌘,** Preferências, **Del** apaga o apoio ou carga escolhido. Num campo de texto as teclas escrevem, como habitual.
  - Painel **Estudo** em caixas: Material (com E e resistência em Z, e aviso de não calibrado), Estudo (a árvore) e Malha e solver com o interruptor **Avançado** (ordem dos elementos e n.º de pontos críticos). Um valor diferente do de origem fica a laranja com uma seta para o repor; um avançado alterado continua à vista.
  - Avisos no canto inferior direito da vista 3D com uma ligação que resolve: "Falta um apoio › Adicionar apoio", "Força 1 é zero › Editar", e o erro de um cálculo com "Ver o registo". Fechar um aviso esconde-o até deixar de ser verdade.
  - Nos Resultados, como a pré-visualização dos slicers: legenda no canto superior esquerdo com a lista do que a cor mostra e os números principais, e um cursor vertical à direita que corta a peça a uma altura.
  - Preferências em separadores (Geral, Unidades, Vista 3D), com os eixos de navegação clicáveis no canto da vista e a câmara ortográfica (também em Vista).
  - Só a funcionalidade e a disposição descritas no guia; nada do código, ícones ou textos do Orca ou do Bambu Studio.

- **Leitor de G-code (pedido 21):**
  - `fea3d.core.slicer.gcode_reader` lê o G-code linha a linha (de um .gcode ou de uma placa de um .gcode.3mf, sem extrair o zip) e devolve cada segmento que extrude, em arrays numpy: início e fim, tipo de linha, largura, altura da camada, camada, ferramenta, filamento, velocidade, temperaturas do bico, da mesa e da câmara, e ventoinha da peça.
  - Percebe os dois dialetos (Bambu Studio e Orca), arcos G2/G3 (também com Z), posições e E absolutos ou relativos, G92, várias ferramentas e os totais e a configuração escritos pelo slicer.
  - Cada coluna cresce num `array.array` e passa para o numpy sem cópia: 64 bytes por segmento, seja qual for o tamanho do ficheiro.
  - `fea3d-gcode placa.gcode.3mf [--plate N] [--npz saída.npz]` mostra o resumo e pode guardar os arrays.
  - No G-code da P2S (travel_case, placa 1): 79 182 linhas e 71 842 segmentos em 0,1 s, 4,6 MB. O filamento ao longo das linhas dá 9672,8 mm, exatamente o total do Bambu Studio. O filamento empurrado sem mover (recuperar retrações, purga) fica contado à parte.
  - A ventoinha da peça é o `M106` sem `P` ou com `P0`/`P1`; a auxiliar (`P2`) e a da câmara (`P3`) da P2S não entram.

- **Perfis de impressora, filamento e processo (pedido 22):**
  - `fea3d.core.slicer.profiles` lê os perfis (presets) do Bambu Studio e do Orca: os que vêm com a app, a cópia mais recente que a app descarrega para `~/Library/Application Support/<slicer>/system` (ganha a versão mais nova de cada fabricante) e os do utilizador (`…/user/<conta>/{machine,filament,process}`).
  - Cada perfil só tem o que muda em relação ao pai (`inherits`); a cadeia é seguida até ao `fdm_*_common`, com os modelos de `include` (os G-codes longos do Bambu). Os nomes procuram-se primeiro no mesmo fabricante, porque cada um tem o seu `fdm_filament_common`; depois na biblioteca de filamentos do Orca.
  - `project_settings(impressora, processo, [filamentos])` junta-os como o `project_settings.config` de um 3MF, para o resto do código os ler da mesma maneira.
  - `fea3d-profiles [nome] [--slicer bambu|orca] [--kind machine|filament|process] [--user] [--key chave]` lista os perfis ou mostra um resolvido, com a cadeia de herança.
  - Neste Mac resolvem-se todos: 3049 perfis do Bambu Studio e 1476 do Orca, incluindo os do Rafael.
  - Os perfis de sistema indicados no `travel_case.3mf` dão os mesmos valores que o projeto guarda (cerca de 400 chaves), exceto as que o utilizador mudou. Muda só a escrita dos números ("8.0" e "8", "100" e "100%").
  - Não dá os valores que nenhum perfil define (cerca de 170 neste projeto): esses estão no código do slicer. Um valor de filamento que só alguns filamentos definem também fica de fora, com aviso.

- **Voxelização do toolpath (pedido 23):**
  - `fea3d.core.geometry.voxelize` põe o plástico de cada linha do G-code numa grelha de voxels: quadrados de 0,5 mm em XY (`size`) e um voxel por camada impressa em Z (ou `layers_per_voxel` camadas juntas), como decidido para o N2.
  - O volume de cada segmento (filamento × secção do filamento) é espalhado ao longo da linha e, se a linha for larga, também na largura. Por isso o volume e a massa (com a densidade de cada filamento) conservam-se exatamente.
  - Cada voxel guarda o volume e a fração de material, a massa, a direção do cordão na camada, a coerência (1 = cordões todos paralelos, 0 = cruzados por igual) e o tipo de linha com mais volume.
  - Só se guardam os voxels com material, e o G-code é tratado em blocos: a memória segue o tamanho da peça, não da caixa à volta.
  - `fea3d-voxels placa.gcode.3mf [--size 0.5] [--layers 1] [--exclude Custom] [--vtu voxels.vtu]` mostra o resumo e pode guardar os voxels para o ParaView.
  - As pontas das linhas que chegam a um bordo em ângulo deixam uma orla de voxels quase vazios fora da peça: um voxel com menos de um quarto de plástico passa-o ao vizinho mais cheio da mesma camada (a massa não muda).
  - Na placa da P2S (travel_case): 523 mil voxels em cerca de 7 s, com 24,196 g; o Bambu Studio diz 24,20 g (−0,01 %, o arredondamento dele). As pontes (bridges) passam de 1 (1,20), porque o cordão de ponte é redondo e mais alto do que a camada.

- **Solver N2 (1): hexaedros por voxel (pedido 24):**
  - `fea3d.core.solver.voxel` faz um hexaedro de 8 nós por voxel com plástico, da largura do voxel e da altura da camada: a malha segue as camadas e cada elemento tem a direção dos seus cordões.
  - Material de cada elemento: o do cordão rodado para a direção do voxel; onde os cordões não concordam (coerência c < 1), a mistura c·C(direção) + (1 − c)·média no plano; vezes a fração de plástico, até 1,5.
  - A fração passa de 1 sobretudo por plástico que a grelha "emprestou" ao vizinho: numa camada maciça varia uns % de voxel para voxel em torno de 1. Cortá-la em 1 deixava uma barra maciça 4 % mais mole; com 1,5 a média mantém-se.
  - Como todos os elementos são caixas, a matriz de cada um é Σ C_ab·P_ab(altura), com P calculado uma vez por altura; a montagem é feita por blocos.
  - Apoios e cargas nas faces exteriores dos voxels, escolhidas a partir das faces da peça como no N1. As faces são alinhadas com os eixos, por isso um apoio deslizante segura a componente normal de cada face.
  - Pedaços soltos (alguns voxels que não tocam o resto) que os apoios não seguram ficam parados, com aviso; se for a peça principal, o cálculo para e diz que movimentos ficam livres.
  - **Verificação (critério do pedido):** uma barra maciça de 30 × 6 × 3 mm, "impressa" a 45°/135° em 15 camadas a partir do seu G-code, encastrada numa ponta. Deslocamento da ponta, N2 contra N1 (tetraedros P2 com o material cruzado): flexão −0,57 %, tração +0,44 %. Com voxels ideais (fração 1 em todo o lado) o solver dá a tração exata.
  - `python -m fea3d.core.verification` mostra esta comparação junto das outras; `python -m fea3d.core.verification.n2_beam` só esta.
  - Ainda não liga ao pipeline nem à interface, nem resolve peças reais inteiras: a placa da P2S teria ~500 mil elementos e 1,5 milhões de incógnitas, o que é o pedido 25 (escala).

- **Solver N2 (2): escala (pedido 25):**
  - A matriz monta-se em blocos 3 × 3 (um por par de nós que partilham um tijolo), com numba, sem cópias intermédias. Os deslocamentos presos ficam na matriz como linhas da identidade, em vez de se copiar a matriz sem eles.
  - Modelos grandes: gradientes conjugados em precisão dupla sobre um operador elemento a elemento (K x calculado tijolo a tijolo, em paralelo por cores de tijolos que não partilham nós), sem guardar a matriz em precisão dupla.
  - Pré-condicionador: multigrid por agregação suavizada do pyamg (movimentos rígidos como espaço quase nulo), construído sobre a matriz em precisão simples e em blocos de nós, com o ciclo V corrido em todos os núcleos (`fea3d.core.solver.multigrid`, alisador de Chebyshev). A precisão simples não serve como operador: arredondar as entradas endurece uma peça esbelta ~10 %. Como aproximação para pré-condicionar serve bem.
  - `python -m fea3d.core.solver.n2_benchmark [células ...]` mede cada etapa numa barra maciça encastrada (45°/135°), cada tamanho no seu processo. `--gcode placa.gcode.3mf` faz o mesmo com uma placa real (base encastrada, 10 N nas faces de cima).
  - **Medições no MacBook Pro M3 Pro (18 GB), 25 nov. 2026:**

    | Células | Incógnitas | Preparar multigrid | Resolver | Total | Iterações | Memória máx. |
    |---|---|---|---|---|---|---|
    | 97 mil | 0,31 M | 1,7 s | 1,9 s | 4,2 s | 45 | 1,4 GB |
    | 292 mil | 0,92 M | 4,6 s | 4,7 s | 11 s | 40 | 3,7 GB |
    | 991 mil | 3,1 M | 21 s | 17 s | 44 s | 43 | 6,9 GB |
    | 1,97 M | 6,1 M | 70 s | 38 s | 2 min | 45 | 6,8 GB |
    | 2,98 M | 9,2 M | 4,5 min | 60 s | 5,9 min | 52 | 9,8 GB |
    | Placa da P2S (travel_case) | 2,1 M | 13 s | 22 s | 43 s | 93 | 5,5 GB |

  - Antes desta mudança: 1,5 milhões de células levavam ~4 min; 3 milhões levavam 33 min, porque a memória apertava os 18 GB. A flecha da barra dá o mesmo em todos os tamanhos (1,07 da teoria de vigas, pelo corte e pelo encastramento), e o caminho iterativo dá o mesmo que o direto até 1e-9.
  - A 3 milhões, o que mais pesa é a preparação do multigrid (pyamg, num só núcleo). Prolongações sem suavizar preparam-se 8× mais depressa, mas precisam de 5× mais iterações e o total fica pior.

- **Vários casos de carga e parafusos (pedido 26):**
  - Um estudo pode ter vários casos de carga: no painel Estudo há uma lista de casos com **+** (novo), e **⋯** para mudar o nome, duplicar ou apagar. Cada caso tem os seus apoios, cargas e parafusos. Se outro caso tiver algum problema, aparece também nos avisos, com uma ligação para o mostrar.
  - Todos os casos são calculados sobre a mesma malha. Cada um fica em `cases/NN/`, e o nível de cima tem o caso que governa (o coeficiente de segurança mais baixo) e a lista de todos. Os Resultados abrem nesse caso e têm uma lista para ver os outros.
  - **Parafuso** (Cargas › Parafuso): escolhe-se a parede do furo, e o FEA3D encontra o eixo, o diâmetro e o comprimento (`fea3d.core.geometry.holes`). A parede liga-se ao eixo do parafuso por uma aranha rígida (RBE2): move-se como um corpo rígido com um nó no eixo, onde atua a força que o parafuso faz na peça. Com "O parafuso segura a peça", o parafuso é um apoio.
  - **Pré-carga:** aperta a peça entre a cabeça e a porca, nas faces planas à volta das pontas do furo até ao diâmetro da anilha (área de apoio). Por omissão, o diâmetro é o dobro do do furo. Se só houver face numa ponta (parafuso roscado na peça), a parede do furo devolve a força. As notas do resultado dão a pressão de apoio debaixo da cabeça e da porca.
  - No solver N1 (`static.add_rigid_links`), cada RBE2 acrescenta 6 incógnitas (3 translações e 3 rotações do nó mestre) à base de restrições. As reações dos apoios não contam o que a aranha transmite.
  - O N2 (voxels) ainda não tem parafusos.

- **Motor de recomendação (pedido 27):**
  - Botão **Recomendar definições…** no painel Estudo. Pede o coeficiente de segurança mínimo, se quiseres o deslocamento máximo, e quantas análises fazer.
  - Varia as paredes (1–6), o enchimento (5–60 %) e as camadas de topo e base (2–8), com uma amostragem em hipercubo latino. Cada amostra corre o N1 completo com essas definições: `AnalysisRequest.settings` sobrepõe-se às do 3MF.
  - Ajusta superfícies de resposta quadráticas ao log do coeficiente de segurança, ao log do deslocamento e à massa. A massa conta as paredes e o topo/base como maciços, e o enchimento à sua densidade; os resultados passam a dizer `mass_g`.
  - Procura numa grelha fina (paredes e camadas inteiras, enchimento de 1 em 1 %) as definições com menos massa que cumprem o objetivo. Escolhe as 3 melhores, diferentes entre si, e volta a analisá-las para confirmar.
  - O resultado fica em `recommendation.yaml`, com as amostras, a qualidade dos ajustes (R²) e as recomendações (previsto contra confirmado). Uma janela mostra-as, abre os mapas de cada uma e exporta o 3MF.
  - O plano pedia a confirmação em N2. Isso precisa do G-code de cada definição, que o FEA3D não faz porque não fatia. O caminho é exportar o 3MF (pedido 28), fatiá-lo e correr o N2 sobre esse G-code.

- **Exportação de 3MF (pedido 28):**
  - `fea3d.core.slicer.export3mf.export_3mf(projeto, destino, objeto, definições)` copia o 3MF ficheiro a ficheiro. Só muda `Metadata/model_settings.config`: as definições entram como definições do objeto, tal como o Bambu Studio e o Orca as gravam quando se muda uma definição só para esse objeto. Os perfis do projeto e o resto da placa ficam iguais, e o original nunca é substituído.
  - Falta o critério "abre no Orca e no Bambu Studio": tens de abrir um 3MF exportado nos dois e confirmar que as definições aparecem no objeto.

- **Relatório PDF e exportação (pedido 29):**
  - **Ficheiro › Exportar relatório PDF…** (⇧⌘E), **Exportar mapas em PNG…** e **Exportar campos para o ParaView…** (.vtk ou .vtu) para os resultados mostrados. Também pela linha de comandos: `fea3d-report pasta-de-resultados [-o relatório.pdf] [--png pasta] [--vtk campos.vtk] [--language pt|en]`.
  - O relatório (jinja2 + WeasyPrint, A4) tem os resultados em cartões (coeficiente de segurança com intervalo, deslocamento, von Mises, massa), todos os casos de carga, os mapas (coeficiente de segurança, deslocamento, σ33), os pontos críticos, as entradas e as hipóteses. As entradas são o projeto, a peça, o material com as constantes e o aviso de não calibrado, as definições de impressão, a malha e cada caso de carga item a item.
  - Está na língua da app. Os mapas são desenhados fora do ecrã pelo pyvista, com a escala do coeficiente de segurança de 0 a 5, como na app.
  - Os resultados passam a guardar estas entradas (`inputs` no `results.yaml`). Os resultados antigos também dão relatório, mas sem essa parte.

- **Sistema de design no Qt (pedido 30):**
  - O tema (`ui/theme.py`) passa a ter tokens: cores (`LIGHT`/`DARK`), uma escala de tipografia (`TYPE`, em px) e raios (`RADIUS`). A folha de estilo usa estes tokens, em vez de números soltos. Também ganha separadores (Preferências), legendas e dicas.
  - Tipo de letra Inter (SIL OFL): é carregado de `ui/assets/fonts` quando lá estiver; senão usa o instalado no Mac; senão fica o do sistema.
  - Ícones Lucide (ISC): `ui/icons.py` usa o SVG de `ui/assets/lucide` para cada ícone com equivalente (pasta, procurar, casa, avisos…). Os apoios, os roletes e a pressão continuam desenhos do FEA3D, porque o Lucide não tem esses símbolos. Sem os ficheiros, ficam os desenhos próprios, no mesmo estilo.
  - Falta rever no Mac, como diz o pedido.

- **Regressão numérica e CI (pedido 31, marco MVP2):**
  - `tests/regression` calcula números que resumem cada etapa e compara-os com `tests/regression/golden.yaml`:
    - flecha da viga (pedido 03/13);
    - placa com furo e cilindro de Lamé (15);
    - barra N2 contra N1 (24);
    - rigidez do gyroid a 30 % (11);
    - coeficiente de segurança de Tsai-Wu (14);
    - o pipeline N1 inteiro na caixa de teste (13–20 e 27).
  - Tolerâncias: 1e-6 nas etapas determinísticas e 5 % no pipeline N1, porque a malha do fTetWild não se repete exatamente. Duas corridas seguidas dão os mesmos valores.
  - Depois de uma mudança intencional: `FEA3D_UPDATE_GOLDEN=1 pytest tests/regression`, e rever a diferença do `golden.yaml` no commit.
  - O CI (GitHub Actions, macOS arm64) corre em dois trabalhos lado a lado: cálculo (com o ruff e a regressão) e interface. Cada um tem 45 min, guarda as tabelas RVE em cache entre corridas, e lista os 15 testes mais lentos.

- **Firmware da bancada (pedido 32):** `firmware/bancada` (PlatformIO, ESP32 DevKit, Arduino).
  - Liga o HX711 da célula de carga ao DOUT GPIO16 e ao SCK GPIO17 (RATE a VCC para 80 leituras/s). Um encoder linear em quadratura, opcional, liga-se ao GPIO32/33 para o deslocamento. Nenhum pino de arranque é usado.
  - O HX711 é lido diretamente, sem bibliotecas de fora. A calibração fica na memória flash (NVS).
  - Pela porta USB (115200 baud): `T` tara, `C <gramas>` calibra com uma massa conhecida, `E <mm>` mm por passo do encoder, `Z` zera o deslocamento, `S`/`P` começa e para de enviar, `I` mostra a informação. Cada leitura chega como `D,<ms>,<bruto>,<força N>,<deslocamento mm>`.
  - Compila (`pio run` em `firmware/bancada`). Falta o critério do pedido: montar a bancada e confirmar a leitura com massas conhecidas.

- **Aquisição e análise de ensaios (pedido 33):** `fea3d.lab` e o comando `fea3d-tests`.
  - `fea3d-tests record /dev/cu.usbserial-… ensaio.csv --tare` grava força e deslocamento até o provete partir (a força cai abaixo de metade do pico). Precisa do pyserial, já acrescentado ao `requirements.in`.
  - `fea3d-tests analyse a.csv b.csv … --width 5 --thickness 2 --gauge 25 [--yaml resumo.yaml]` dá, por provete, o módulo (declive entre 0,05 % e 0,25 % de extensão, como na ISO 527-1), a resistência e a extensão na rotura. Para o conjunto dá a média, o desvio-padrão, o coeficiente de variação e o valor característico média − k·s (fractil de 5 %, EN 1990 anexo D, Vx desconhecido; k = 2,33 com 5 provetes).
  - O deslocamento da bancada inclui as folgas e a deformação das amarras. Para o módulo verdadeiro é preciso medir o deslocamento só no comprimento de referência, com um extensómetro.

- **Modelo térmico simplificado (pedido 34):** `fea3d.core.thermal.model`.
  - Volumes finitos sobre os voxels do G-code (pedido 23). Cada voxel é uma temperatura, com a capacidade térmica do seu plástico. Há condução pela face partilhada com os vizinhos, convecção nas faces sem vizinho ativo (o `h` inclui a ventoinha) e contacto com a cama na primeira camada.
  - Ativação ao ritmo do G-code: cada voxel nasce à temperatura do bico quando o bico lá passa. O tempo vem dos segmentos que extrudem, à sua velocidade. Faltam as viagens e as acelerações, por isso os tempos saem um pouco curtos; `deposition_times(..., total=...)` acerta-os pela estimativa do slicer.
  - Passo explícito, o maior estável (cerca de 0,3 s para voxels de 0,5 × 0,5 × 0,2 mm em PLA). Cada passo é um produto esparso, sem sistema a resolver quando os voxels ativos mudam.
  - **Critério do pedido:** reproduz o arrefecimento de um voxel no ar (exponencial, 0,1 %) e o de uma coluna de 50 camadas pela cama (solução em série da placa 1-D, 2 %).
  - As propriedades do PLA (condutividade, calor específico, Tg) e os coeficientes de convecção são indicativos.

- **Cicatrização e ligação entre camadas (pedido 35):** `fea3d.core.thermal.healing` e o comando `fea3d-thermal placa.gcode.3mf [--vtu saída.vtp]`.
  - O grau de cicatrização χ da interface debaixo de cada voxel é (∫ dt / t_rep(T))^¼, até 1, só acima de Tg. A temperatura da interface é a média das duas camadas. t_rep(T) = t_ref · a_T, com a_T de WLF ou de Arrhenius (modelo de reptação de de Gennes e Wool & O'Connor).
  - χ entra no material: a resistência entre camadas (Zt e corte em Z) é multiplicada por χ, e a rigidez em Z por s0 + (1 − s0)·χ (s0 = 0,8: uma má ligação perde resistência muito antes de perder rigidez). O N2 já aceita χ por voxel (`voxel_stiffness(..., bond=χ)`).
  - O WLF usa as constantes universais referidas a Tg (17,44 e 51,6), com t_rep de referência por plástico (`PRESETS`: PLA, PETG, ABS, ASA; `--plastic`). Os valores são indicativos até à calibração.
  - Na placa da P2S (ABS): 523 mil voxels e 60 min de impressão simulados em 15 min. Deu χ médio de 0,12. É baixo; o passo explícito de 0,3 s não acompanha os primeiros instantes depois de cada camada ser posta. Fica para afinar com ensaios.

- **N2 na app:** no painel Estudo, **Malha e solver › Nível** escolhe N1 ou N2.
  - O N2 analisa o plástico do G-code fatiado (procurado ao lado do 3MF, ou em **G-code…**) voxel a voxel, com os mesmos casos de carga e os mesmos resultados do N1.
  - Com **Ligação entre camadas** (avançado), as interfaces ficam mais fracas pela sua cicatrização (pedido 35).
  - O N2 usa a orientação e as definições do G-code e ainda não tem parafusos.
  - `fea3d.compute.n2`; a tensão nos cordões é a da voxel dividida pela fração de plástico.

- **Calibração de materiais (pedido 36):**
  - Os materiais guardam as constantes medidas (média, desvio, número de provetes e valor característico) e fatores de redução (carga prolongada, envelhecimento, modelo).
  - No painel, **Calibrar a partir de ensaios…** abre o assistente: material de partida, tamanho dos provetes e os CSV de cada direção (ao longo do cordão, através do cordão, entre camadas).
  - Com 3 ou mais provetes nas três direções o material fica calibrado, com as resistências características vezes os fatores de redução. O material calibrado vai para a biblioteca do utilizador (`~/Library/Application Support/FEA3D/materials.yaml`), que a app lê depois da de origem; na lista aparece com ✓.
  - `fea3d.core.materials.calibration`.

- **Temperatura de serviço e humidade (pedido 37):**
  - Cada material tem pontos de rigidez e resistência relativas em função da temperatura e da humidade relativa, interpolados entre si.
  - Na biblioteca os valores são **provisórios**, da ordem dos publicados: por exemplo, o PLA perde metade da rigidez a 55 °C e quase tudo perto dos 60 °C (Tg).
  - No painel, **Temperatura** e **Humidade** na caixa Material. O cálculo usa o material nessas condições e diz o fator nas notas.

- **Coeficiente de segurança em intervalo e validação (pedido 38):**
  - Com um material calibrado, o intervalo do coeficiente de segurança vem da dispersão medida das resistências: ±1,645 CoV, com o mínimo de ±10 % do próprio modelo. Sem calibração continua ±30 %.
  - `fea3d-validate casos.yaml` compara a carga de rotura prevista (carga aplicada × coeficiente de segurança) com a medida na bancada, caso a caso. Por material, dá a razão medido/previsto e quantas roturas caíram no intervalo. Falta o critério do pedido: peças reais partidas.

- **Empacotamento macOS (pedido 39):** `packaging/macos/build.sh`.
  - Faz a app com PyInstaller (`fea3d.spec`: arm64, macOS 14+, abre ficheiros .3mf) e verifica que arranca.
  - Com `DEVELOPER_ID` assina-a com hardened runtime (`entitlements.plist`: JIT para o numba). Com `NOTARY_PROFILE` notariza-a e agrafa o .dmg.
  - Falta a conta Apple Developer. A compilação ainda não foi corrida (o PyInstaller não está instalado no ambiente).

- **Licenças (pedido 40):** `fea3d.licensing`.
  - Chaves Keygen assinadas com Ed25519, verificadas sem internet (verificação Ed25519 em Python puro, testada com os vetores do RFC 8032). Há ativação da máquina pela API do Keygen e funcionalidades por plano (`PLANS`).
  - **Enquanto não houver a chave pública do produto, a app é a beta: tudo ligado, sem licença.** Falta a conta Keygen e decidir os planos e o preço.

- **Atualizações (pedido 41):** `fea3d.updates`. Três segundos depois de abrir, a app lê em segundo plano um feed JSON (`{"version", "url", "notes"}`). Se houver versão nova, mostra um aviso com **Descarregar**; também em Ajuda › Procurar atualizações. Sem feed (falta o site de downloads), não faz nada.

- **Comentários do beta e versão 1.0.0 (pedido 42):**
  - **Ajuda › Enviar comentário…** grava na Secretária um zip com o texto, a versão, o Mac, o registo e o resumo dos resultados, nunca a peça. O utilizador envia-o por onde quiser.
  - A versão passa a 1.0.0.

- **Instalador, ícone, materiais próprios e eixos (pedidos do Rafael, 29 nov. 2026):**
  - **App para macOS:** `bash packaging/macos/build.sh` faz `dist/FEA3D.app` (PyInstaller, arm64, cerca de 1 GB) e `dist/FEA3D-<versão>.dmg`. No .dmg, a app aparece ao lado de um atalho para Aplicações: instala-se arrastando-a para lá.
    - Construída e testada neste Mac: arranca e abre o `travel_case.3mf`.
    - Sem assinatura, o macOS pede, da primeira vez, botão direito › Abrir. Com a conta Apple Developer, o mesmo script assina-a e notariza-a.
  - **Atualizar:** o aviso "Saiu o FEA3D X" tem **Atualizar**. Descarrega o instalador novo para Transferências e abre-o. No Mac arrasta-se a app nova por cima da antiga em Aplicações; no Windows o instalador substitui a versão anterior.
  - **Windows:** `packaging/windows/build.ps1` (PyInstaller e Inno Setup, x64) faz `FEA3D-<versão>-setup.exe`. Instala em Programas, cria atalhos e associa os .3mf; correr um instalador mais novo atualiza por cima. **Ainda não foi construído nem experimentado:** precisa de um PC com Windows. Os dados do utilizador ficam em `%APPDATA%\FEA3D` (`fea3d.paths`).
  - **Ícone:** `src/fea3d/ui/assets/icon.svg`, desenho próprio (uma peça em camadas com o mapa de cores e a carga), no índigo da app. `python packaging/macos/make_icon.py` faz o `FEA3D.icns` (Mac) e o `FEA3D.ico` (Windows).
  - **Novo material…** (caixa Material): parte de um material da biblioteca e deixa escrever as constantes elásticas, as resistências e a densidade, por exemplo da ficha técnica do filamento. Recusa constantes que não são físicas (rigidez que não é definida positiva) e grava na biblioteca do utilizador, como não calibrado.
  - Os eixos XYZ voltaram ao canto inferior esquerdo da vista 3D, com as cores dos eixos da placa: X vermelho, Y verde, Z azul.

## Instalar o ambiente

Requer um Mac com Apple Silicon, macOS 15 ou mais recente e Homebrew.

```bash
bash ambiente/setup_mac.sh
```

O script instala o Python 3.13 e o pango pelo Homebrew e cria o ambiente em `~/.venvs/fea3d`, fora do Desktop, para não o pôr a sincronizar com o iCloud. Depois instala as bibliotecas de `ambiente/requirements.in`, confirma que todas importam e guarda as versões instaladas em `ambiente/requirements.lock.txt`.

Para usar o ambiente: `source ~/.venvs/fea3d/bin/activate`

O script também instala o pacote `fea3d` em modo editável e pára com erro se alguma biblioteca não importar.

## Correr as verificações

Com o ambiente ativo, na pasta FEA3D:

```bash
ruff check .            # erros e estilo
ruff format --check .   # formatação (ruff format . corrige)
pytest                  # testes
```

Um pedido só conta como feito quando os três passam sem erros.

## Repositório Git e GitHub

Uma vez só, na pasta FEA3D (o `gh` instala-se com `brew install gh` e liga-se com `gh auth login`):

```bash
git init -b main
git add .
git commit -m "Pedido 01: repositório e estrutura"
gh repo create fea3d --private --source=. --push
```

Cada push para `main` corre o CI. Os minutos de macOS gastam a quota gratuita do GitHub cerca de dez vezes mais depressa do que os de Linux, por isso o CI ignora alterações só em `.md`, `clickup/` e `especificacao/`, e um push novo cancela o anterior que ainda esteja a correr.

Se o Desktop sincronizar com o iCloud, a pasta `.git` também sincroniza, e o iCloud pode criar cópias em conflito dentro dela. Nesse caso convém mover a pasta FEA3D para fora do Desktop (por exemplo `~/Developer/FEA3D`).

## Importar as tarefas no ClickUp

1. No "Rafael Andrés Maio workspace", criar a pasta "FEA3D — App de FEA para peças FDM" e as 6 listas da tabela.
2. Para cada CSV, abrir Settings › Imports / Exports › Import items › Spreadsheet (ou clicar com o botão direito na pasta › Imports › Spreadsheet files).
3. Em "Select location", escolher a lista do ficheiro; no formato de data, escolher Year-Month-Day.
4. Confirmar que as colunas (Task Name, Description content, Start date, Due date, Priority, Tags) ficaram nos campos certos e importar.

| Ficheiro | Lista | Tarefas |
| --- | --- | --- |
| `FEA3D_F0_Fundacao_e_especificacao.csv` | F0 · Fundação e especificação (nov–dez 2026) | 13 |
| `FEA3D_F1_MVP1_pipeline_N1.csv` | F1 · MVP1 — pipeline N1 homogeneizado (jan–mar 2027) | 14 |
| `FEA3D_F2_MVP2_Gcode_N2_UI.csv` | F2 · MVP2 — G-code, N2 e UI profissional (abr–jun 2027) | 11 |
| `FEA3D_F3_Termico_calibracao_validacao.csv` | F3 · Térmico, calibração e validação (jul–set 2027) | 9 |
| `FEA3D_F4_Produto_e_lancamento.csv` | F4 · Produto e lançamento (out–nov 2027) | 9 |
| `FEA3D_Backlog_v2_e_decisoes_pendentes.csv` | Backlog v2+ e decisões pendentes | 9 |

A prioridade vai em número (1 urgente, 2 alta, 3 normal, 4 baixa). A revisão semestral da concorrência não fica recorrente com a importação: a repetição de seis em seis meses tem de ser ativada na própria tarefa.
