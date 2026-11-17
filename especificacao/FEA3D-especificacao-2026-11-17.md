# FEA3D — Especificação e decisões do projeto

Cópia de 17 nov. 2026 · Rafael Maio · versão online e editável: https://claude.ai/artifact/U3LjgpXbtCuxPDbXUYfycL

## Resumo

A FEA3D (nome de trabalho) é uma app de desktop comercial que faz análise estrutural por elementos finitos de peças FDM, usando os dados reais de impressão do Orca Slicer / Bambu Studio (3MF e G-code) para calcular mapas de tensão, coeficientes de segurança e pontos críticos, e para recomendar configurações do slicer.

- **Autor e contexto:** Rafael Maio, estudante da UA (Aveiro) e membro da FSPT; desenvolvimento a solo, com apoio do Claude.
- **Estado:** fase de definição; nenhum código de aplicação escrito. Plano de 63 tarefas + 4 de análise competitiva criado no ClickUp; ambiente de desenvolvimento preparado (a refazer para a stack PySide6).
- **Diferencial pretendido:** FEM completo com material ortotrópico, base de dados de materiais calibrados, ligação térmica à qualidade da adesão entre camadas e motor de recomendação, para quem usa Orca/Bambu e com tudo configurável.
- **Principal risco:** capacidade. Com 2–4 h/semana, o âmbito total (~540 h) levaria cerca de 3,5 anos; o plano de 12 meses não é exequível sem reduzir âmbito.
- **Próximos passos:** o Rafael escolher a opção de plano A/B/C (secção 13), confirmar PySide6 + PyVistaQt e a opção do TPU; fornecer um .gcode.3mf real da P2S; depois reajustar datas no ClickUp e regenerar o script de instalação.

## Decisões tomadas

O que o Rafael decidiu, ou aceitou explicitamente, e em que ponto da conversa.

| Tema | Decisão | Origem |
| --- | --- | --- |
| Objetivo | Produto para vender, não só uso pessoal | Respostas 1.1 |
| Tipo de peças | Peças gerais, todos os casos | Respostas 1.2 |
| Plataforma | macOS primeiro; multiplataforma no futuro | Resposta 2.4 |
| Licenças | Verificar licenças de todas as bibliotecas | Resposta 2.7 |
| Configurabilidade | A app não é só para o autor: materiais, parâmetros e perfis configuráveis | Resposta 3.8 |
| Profissionalismo | A forma mais profissional de implementar cada parte | Resposta 3.9 |
| Papel da app | Apenas analisar, com possibilidade de exportar o 3MF | Resposta 3.10 |
| Saídas | Todas as saídas previstas (mapas, SF, pontos críticos, recomendações, relatório) | Resposta 5.15 |
| Interface | Selecionar faces com o rato, com valores numéricos | Resposta 5.16 |
| Materiais prioritários | PLA, PETG, ASA/ABS e TPU, com dureza configurável | Mensagem sobre materiais |
| Idiomas | Inglês e português, com troca nas preferências | Mensagem sobre idiomas |
| Equipa | Desenvolvimento a solo, com ajuda do Claude | Mensagem sobre equipa |
| Stack | PySide6 + PyVistaQt (substitui Tauri + React + FastAPI) | Consequência de "a solo" |
| Disponibilidade | 2–4 horas por semana | Mensagem sobre horas |
| Proteção | Direitos de autor (automáticos) como base, sem patente por agora | Mensagem "fica apenas protegido…" |
| Preço | Modelo ainda por decidir | Mensagem sobre preço |
| Gestão | Plano no ClickUp (pasta com 5 fases + backlog) e tarefas de análise competitiva | Pedidos de ClickUp |

## Decisões em aberto e hipóteses assumidas

O que falta o Rafael decidir, e o que foi assumido provisoriamente até haver resposta.

| Tema | Estado | Hipótese ou opções |
| --- | --- | --- |
| Plano de 12 meses | Em aberto | A: reajustar para F0 + MVP1 + primeira validação até nov. 2027, roadmap F2–F4 em 2028–2029 (recomendada). B: manter o âmbito e aceitar atraso. C: blocos intensivos nas férias |
| Stack | A confirmar | PySide6 + PyVistaQt + PySide6-QtAds |
| TPU | Em aberto | A: linear na v1, TPU "indicativo" com aviso, não linear completo no fim da F3. B: não linear já na v1 |
| N1 e N2 | Assumido | N1 no MVP1, N2 no MVP2 |
| Térmico | Assumido | Fator térmico simples na v1, térmico completo na F3 |
| Coeficiente de segurança | Assumido | Reportado como intervalo, não como número único |
| Relatório | Assumido | PDF |
| Validação | Assumido | Casos analíticos + Fusion 360 + ensaios próprios |
| Repositório | Assumido | GitHub privado |
| Modelo de preço | Em aberto | Licença perpétua, subscrição ou versão gratuita limitada |
| "Baixar o 3MF" | A confirmar | Exportar 3MF com as recomendações aplicadas |
| Ficheiros de exemplo | Em falta | Um .gcode.3mf da P2S e um 3MF do Orca, para verificar os marcadores reais |
| Tarefas legais no ClickUp | Em aberto | Pesquisa de patentes/FTO, advogado, NDA, marca INPI, verificação de IP na UA/FSPT: só se o Rafael disser que sim |

## Âmbito e níveis de fidelidade

A app analisa, não fatia: lê o que o slicer produziu, calcula e só exporta um 3MF com as recomendações aplicadas. Três níveis de modelo permitem trocar rapidez por fidelidade.

| Nível | Modelo | Elementos | Uso | Versão |
| --- | --- | --- | --- | --- |
| N1 | Regiões homogeneizadas (paredes, topo/base, enchimento) com propriedades efetivas | Tetraedros | Análise rápida e varrimentos de otimização | MVP1 (assumido) |
| N2 | Voxelização do G-code com orientação local do cordão | Hex8 | Confirmação das 2–3 melhores configurações | MVP2 (assumido) |
| N3 | Resolução ao nível do cordão, com elementos coesivos entre cordões | Coesivos | Investigação | Fora da v1 |

**Dentro do âmbito:** peças gerais; cargas e apoios definidos clicando em faces com valores numéricos; mapas de tensão e deslocamento; coeficiente de segurança; pontos críticos; recomendação de configuração; relatório; exportação de 3MF.

**Fora do âmbito:** fatiar ou controlar a impressão; fork do Orca Slicer; elementos coesivos ao nível do cordão (N3).

## Modelo físico

Uma peça FDM não é isotrópica: o modelo tem de tratar o material como ortotrópico, com a resistência na direção Z e entre cordões dependente da qualidade da ligação entre camadas.

### Material ortotrópico

Eixos locais: 1 ao longo do cordão, 2 transversal no plano, 3 na direção Z (empilhamento de camadas). São 9 constantes elásticas: E1, E2, E3, G12, G13, G23, ν12, ν13, ν23.

### Critério de falha: Tsai-Wu

Coeficientes: F1 = 1/Xt − 1/Xc e F11 = 1/(Xt·Xc), o mesmo para as direções 2 e 3; F44 = 1/R², F55 = 1/S², F66 = 1/T²; F12 = −½√(F11·F22). O coeficiente de segurança exato obtém-se da equação a·R² + b·R − 1 = 0:

```latex
a = F_{ij}\sigma_i\sigma_j, \quad b = F_i\sigma_i, \quad SF = \frac{2a}{-b + \sqrt{b^2 + 4a}}
```

Além do critério, a app mostra σ33, τ13 e τ23 (risco de delaminação), e não apenas a tensão de von Mises.

### Enchimento por homogeneização

As propriedades efetivas do enchimento vêm de um RVE periódico por padrão e densidade; Gibson-Ashby fica só como alternativa de recurso:

```latex
C_{eff} = \frac{1}{|Y|}\int_Y C(y):(I + \nabla\chi)\,dy
```

### Térmico e cicatrização

- Condução transitória com ativação de elementos, convecção (ventoinha e câmara) e cama como condição de Dirichlet.
- Grau de cicatrização entre cordões χ = min(1, (ξ/t_rep)^¼), com ξ = ∫ dt / a_T(T(t)); a_T segue WLF (amorfos) ou Arrhenius (semicristalinos).
- Vazios reduzem E3 e a resistência em Z.
- Na v1 usa-se um fator térmico simples; o modelo completo fica para a F3 (hipótese assumida).

## Parâmetros de entrada e saídas

A app lê a configuração já resolvida do slicer, para que qualquer perfil do utilizador funcione, e pede apenas o que o slicer não sabe: as cargas.

| Origem | Entradas |
| --- | --- |
| 3MF / G-code (slicer) | Geometria; altura de camada; largura do cordão; n.º de paredes; padrão e densidade de enchimento; camadas superior e inferior; orientação na cama; temperaturas de bico e cama; ventoinha; velocidade; material |
| Material (base de dados configurável) | 9 constantes ortotrópicas; resistências Xt, Xc, R, S, T; tipo de modelo; parâmetros de cicatrização térmica; fator de qualidade de ligação entre camadas |
| Utilizador | Faces fixas e faces carregadas (clicando nas faces, com valores numéricos); direção e intensidade das cargas; coeficiente de segurança alvo; deflexão admissível; unidades e idioma |

| Saída | Conteúdo |
| --- | --- |
| Mapas | Tensão (von Mises e componentes, incluindo σ33, τ13, τ23), deslocamento, coeficiente de segurança Tsai-Wu |
| Pontos críticos | Localização e valor, com sondas por clique |
| Coeficiente de segurança | Reportado como intervalo |
| Recomendação | Configuração do slicer que minimiza massa ou tempo com SF ≥ alvo e deflexão ≤ admitida |
| Relatório | PDF (hipótese assumida) |
| Exportação | 3MF com modificadores/perfil das recomendações (a confirmar) |

**Motor de recomendação:** amostragem LHS do espaço de parâmetros, superfície de resposta sobre N1, e confirmação das 2–3 melhores em N2.

## Integração com Orca Slicer e Bambu Studio

A app lê os ficheiros que o slicer produz e nunca incorpora código dele: Orca e Bambu Studio são AGPL, por isso não há fork.

- **3MF:** ler `project_settings.config` e `model_settings.config` para obter a configuração resolvida (assim funcionam os perfis de qualquer utilizador).
- **G-code e .gcode.3mf:** ler trajetórias e largura/altura de cordão pelos marcadores `;TYPE`, `;WIDTH`, `;HEIGHT` e `;LAYER_CHANGE`. Estes marcadores ainda não foram verificados num ficheiro real da P2S.
- **Disparo:** script de pós-processamento ou observador de ficheiros (file watcher) que abre a análise quando o slicer exporta.
- **Retorno:** exportar um 3MF com as recomendações aplicadas (modificadores e perfil); a app não fatia.

**Em falta:** um `.gcode.3mf` da Bambu Lab P2S e um 3MF de projeto do Orca para validar o parser.

## Arquitetura e stack

A interface PySide6 e o cálculo correm em processos separados, ligados por sinais de progresso e cancelamento (QProcess); a base de materiais alimenta os dois.

Diagrama (desenhado na versão online), em texto:

- **Orca Slicer e Bambu Studio** geram 3MF e G-code, que entram no processo de cálculo.
- **Processo de cálculo:** leitura de 3MF e G-code (lib3mf, trimesh) → malha e homogeneização (fTetWild, gmsh, RVE periódico) → solver FEM e térmico (scikit-fem, scipy, pyamg, numba) → recomendação (LHS + superfície de resposta).
- **Aplicação (PySide6):** vista 3D (PyVistaQt, VTK); painéis e opções (QtAds, EN e PT); cargas e apoios (seleção de faces); relatório e 3MF (WeasyPrint, lib3mf). Troca dados com o processo de cálculo nos dois sentidos.
- **Base de dados de materiais configurável:** tipo de modelo, constantes e resistências por material; alimenta os dois processos.
- **CalculiX:** executável externo, só para verificação.

O Orca/Bambu Studio só produz ficheiros que a app lê; o CalculiX serve apenas para verificação cruzada.

- **Interface:** PySide6 (LGPL), PyVistaQt/VTK para seleção, cortes, limiares e sondas, PySide6-QtAds para painéis acopláveis, tema escuro próprio (Inter, ícones Lucide).
- **Cálculo:** numpy, scipy, numba, pyamg, trimesh, manifold3d, meshio, lib3mf, pytetwild (fTetWild), gmsh, pyvista; scikit-fem como solver principal; FEniCSx/PETSc opcionais.
- **Dados e relatório:** pint (unidades), pydantic e pyyaml (esquemas), WeasyPrint e jinja2 (relatório PDF), pytest.
- **Distribuição:** PyInstaller ou Nuitka, com assinatura e notarização da Apple.
- **Idiomas e unidades:** inglês e português desde a F1, por omissão o idioma do sistema; unidades e separador decimal configuráveis em separado.
- **Preço:** *feature flags* previstas para um modelo de preço futuro.
- **Substituída:** a alternativa Tauri 2 + React + three.js + FastAPI foi abandonada ao decidir-se desenvolver a solo.

## Materiais e tipos de modelo

O esquema de material tem um campo "tipo de modelo", porque os quatro materiais prioritários não se comportam da mesma forma. Os valores numéricos vêm de uma base de dados configurável e calibrada com ensaios próprios; nenhum valor foi fixado nesta fase.

| Material | Tipo de modelo | Notas |
| --- | --- | --- |
| PLA | Linear ortotrópico | Caso base da v1 |
| PETG | Elástico-plástico | Cedência antes da rutura |
| ABS / ASA | Linear | Sensível à temperatura e à câmara; ligação entre camadas depende do térmico |
| TPU | Hiperelástico (Neo-Hookean, Yeoh ou Ogden) | Grandes deformações; falha por extensão; a dureza Shore A serve só como ponto de partida |

**TPU — decisão pendente:** opção A, modelo linear na v1 com o TPU marcado como "indicativo" e aviso visível, e não linear completo no fim da F3; opção B, não linear já na v1. A dureza do TPU fica configurável.

## Validação e calibração

Sem ensaios físicos a app não tem credibilidade: a base de dados de materiais calibrados é o principal fosso competitivo do produto.

- **Provetes:** ISO 527-2 tipo 1BA ou ASTM D638, com a ressalva de que as normas não foram escritas para FDM. Os provetes têm de usar os mesmos parâmetros de impressão da peça: um contorno extra deixou provetes cerca de 60% mais fortes.
- **Orientações:** plano, de lado (on-edge), Z e ±45°.
- **Bancada:** célula de carga + HX711 + ESP32.
- **Resistência característica:** média − k·σ em vez de um SF arbitrário de 2–3; o SF é reportado como intervalo.
- **Casos de verificação:** viga, placa com furo, cilindro; comparação cruzada com o CalculiX (executável externo, licença GPL).
- **Comparação com concorrentes:** orca-strength-check e Smart Slice sobre as mesmas peças.
- **Validação assumida:** casos analíticos + Fusion 360 + ensaios próprios.

## Panorama competitivo

Existem soluções parciais, mas nenhuma reúne FEM completo, materiais calibrados, ligação térmica e recomendação para quem usa Orca/Bambu. O Rafael considera o NoviPath um tipo de software diferente; a sobreposição técnica existe, e o que o distingue deve ficar claro no posicionamento.

| Produto | O que é | Limites relevantes |
| --- | --- | --- |
| NoviPath (Novineer / Stratasys) | Análise de peças impressas integrada no GrabCAD Print Pro | Empresarial; materiais Stratasys (Nylon 12CF, Antero 800NA, Ultem 9085); declara erro de 5–18% contra 120% do FEA genérico (alegação do fabricante); acesso antecipado Stratasys no 2.º trimestre de 2026 |
| Smart Slice (Teton) | Plugin para o Cura, FEA na nuvem | Otimiza enchimento, paredes e altura de camada; subscrição; estado atual não confirmado |
| orca-strength-check (Karusa) | Script para o Orca | Teoria de vigas, não FEA; erro ±30%; constante de adesão; uma só carga; sem validação física; Apache-2.0 |
| Strecs3D | Tensão por VTK gera 3MF de enchimento variável | Não é um solver de FDM completo |
| Digimat-AM | Simulação industrial de fabrico aditivo | Industrial, preço e complexidade fora do alvo |
| Conversores G-code → Abaqus (académicos) | Pipelines de investigação | Sem produto nem suporte |

**Nicho defensável:** FEM completo, materiais calibrados, fator térmico/adesão, recomendação para Orca e Bambu, tudo configurável.

**Aviso:** o repositório "OrcaSlicer-install" não é oficial (o oficial é OrcaSlicer/OrcaSlicer): não descarregar.

**No ClickUp:** 4 tarefas — webinar do NoviPath, teste do orca-strength-check, teste do Smart Slice e revisão semestral do panorama.

## Proteção, licenças, financiamento e legal

Nada nesta secção é aconselhamento jurídico: um advogado deve confirmar licenças, titularidade e estrutura antes de vender.

### Proteção da ideia

- **Direitos de autor:** automáticos sobre o código; registo na IGAC opcional. É a base escolhida pelo Rafael.
- **EULA proprietária** para distribuição.
- **Segredo comercial:** CPI arts. 313–320 e Diretiva (UE) 2016/943; exige medidas razoáveis de proteção e NDAs.
- **Marca:** INPI, cerca de 139,56–148,71 € por classe online, classes 9 e 42, 3–4 meses, só vale em Portugal; o único símbolo válido é ® depois do registo.
- **Patente:** só para métodos técnicos específicos; qualquer divulgação pública anterior destrói a novidade. Fazer pesquisa de anterioridade e liberdade de operação (Espacenet, Google Patents).
- **Titularidade:** verificar com os regulamentos da UA e com a FSPT quem detém a propriedade intelectual.
- **Fosso real:** a base de dados de materiais calibrados.

### Licenças das bibliotecas

| Componente | Licença | Decisão |
| --- | --- | --- |
| PySide6 | LGPL | Usar |
| PyQt | GPL | Evitar |
| fTetWild | MPL-2 | Usar |
| CalculiX | GPL | Só como executável externo de verificação |
| TetGen / CGAL | AGPL / GPL | Evitar |
| Gmsh | GPL | Confirmar exceções antes de distribuir |
| Orca / Bambu Studio | AGPL | Só ler os ficheiros que produzem |

### Financiamento e crowdfunding

- **Kickstarter:** a lista oficial de países exclui Portugal; criar entidade nos EUA (ex.: Stripe Atlas) tem implicações fiscais e legais.
- **Alternativas:** Indiegogo e BackerKit aceitam Portugal; Ulule e Startnext via entidades da UE; PPL a nível nacional.
- **Lei 102/2015:** plataformas de donativo ou recompensa notificam a DGC; a recompensa obriga à entrega. Capital ou empréstimo implica CMVM e o Regulamento (UE) 2020/1503.
- **Apoios:** StartUP Voucher Innovate (licenciados até 29 anos; encerrou a 25 ago. 2026), Start from Knowledge (confirmar), gabinete de empreendedorismo da UA. O plano académico da SimScale só serve para teses.
- **Momento:** só lançar crowdfunding depois de uma demo do MVP1.

## Plano, capacidade e ClickUp

O plano de 12 meses foi montado a pensar em 10 h/semana; com 2–4 h/semana não cabe. A estimativa grosseira é de cerca de 540 h no total, ou seja, cerca de 3,5 anos a 3 h/semana.

| Fase | Horas estimadas |
| --- | --- |
| F0 | 40 |
| F1 | 130 |
| F2 | 160 |
| F3 | 140 |
| F4 | 70 |
| **Total** | **540** |

**Opções de plano:** A (recomendada) reajustar para F0 + MVP1 + primeira validação até nov. 2027, com o roadmap F2–F4 em 2028–2029; B manter o âmbito e aceitar o atraso; C trabalhar em blocos intensivos nas férias.

**ClickUp** (workspace 90122074039, Space 901210279575): pasta "FEA3D — App de FEA para peças FDM" com as listas F0 a F4 e "Backlog v2+ e decisões pendentes", 63 tarefas, mais 4 tarefas de análise competitiva. Não existe ferramenta para criar um Space, por isso a pasta está num Space existente.

**A atualizar depois de o Rafael decidir:**

- Datas das 67 tarefas (estavam para ~10 h/semana).
- Tarefas de interface: de Tauri/FastAPI/BVH/dockview para PySide6, PyVistaQt, QtAds e sinais do QProcess.
- Internacionalização: mover para a F1.
- Tarefas de TPU e nova tarefa "esquema de material com tipo de modelo".
- Tarefas legais (pesquisa FTO, advogado, NDA, marca INPI, verificação IP na UA/FSPT): só se o Rafael aceitar.

## Ambiente de desenvolvimento e fontes

O ambiente foi preparado no sandbox na nuvem, não no Mac do Rafael, e está desatualizado face à decisão PySide6.

- **Instalação:** o script `setup_mac.sh` (Homebrew, venv, pacotes pip e npm) foi enviado mas não testado num Mac. Tem de ser regenerado para PySide6, pyvistaqt e PySide6-QtAds, sem Node, Rust nem Tauri.
- **Problemas conhecidos:** `gmsh` não importa no sandbox (falta libGLU.so.1); `openvdb` não tem distribuição pip e `petsc4py` não compilou, ambos opcionais via Homebrew.
- **Acesso ao Mac:** só é possível com uma pasta ligada na app de desktop ("Add folder").
- **Dependências de cálculo:** numpy, scipy, numba, pyamg, trimesh, manifold3d, meshio, lib3mf, pytetwild, gmsh, pyvista, scikit-fem, pint, pydantic, pyyaml, WeasyPrint, jinja2, pytest.
- **Interface:** PySide6, PyVistaQt (VTK), PySide6-QtAds, tema escuro próprio (Inter, ícones Lucide).

### Fontes

Factos de licenças, preços do INPI, leis e concorrentes vêm de pesquisas feitas durante a conversa; valores marcados como "a confirmar" não foram verificados. Antes de agir, confirmar com as entidades oficiais (INPI, IGAC, CMVM, DGC) e com um advogado.
