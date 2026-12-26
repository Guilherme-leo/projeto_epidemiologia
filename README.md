# Boatos como epidemia

Modelos compartimentais, usados em epidemiologia, ajustados ao interesse de busca no Google por dois boatos: a taxação do Pix (Brasil, 2025) e o desafio da Momo (Austrália, Estados Unidos, Reino Unido e Brasil, 2019).

## Organização

```
main.py                     programa principal: escolhe e executa um dos casos
requirements.txt            bibliotecas necessárias
dados/
    LEIA-ME.md              origem de cada arquivo de dados
    pix/                    CSV do caso do Pix
    momo/                   CSVs do caso da Momo, um por país
src/
    comum/                  partes usadas pelos dois casos
        trends.py
        modelos.py
        ajuste.py
        estilo.py
    pix/                    caso do Pix
        caso.py
        dados.py
        cenarios.py
        graficos.py
        relatorio.py
    momo/                   caso da Momo
        caso.py
        dados.py
        comparacao.py
        graficos.py
        relatorio.py
```

Ao executar, o programa cria a pasta `resultados/`, com uma subpasta para cada caso.

## Função de cada código

**`src/comum`**

| Código | Função |
|---|---|
| `trends.py` | lê o CSV do Google Trends e recusa séries com dias faltando, repetidos ou vazios |
| `modelos.py` | define as equações dos três modelos e faz a simulação |
| `ajuste.py` | busca os parâmetros em duas etapas, compara os modelos e calcula os intervalos de 95% |
| `estilo.py` | define as cores e o formato das figuras |

**`src/pix`**

| Código | Função |
|---|---|
| `caso.py` | executa as etapas do caso, da leitura às figuras |
| `dados.py` | soma os dois termos de busca e recorta o período do boato |
| `cenarios.py` | simula respostas ao boato em datas anteriores à real |
| `graficos.py` | desenha o ajuste dos modelos (`figura1`) e os cenários (`figura2`) |
| `relatorio.py` | grava as tabelas em CSV e o resumo dos resultados |

**`src/momo`**

| Código | Função |
|---|---|
| `caso.py` | executa as etapas do caso nos quatro países |
| `dados.py` | confere se cada CSV é do país certo e recorta os dias em torno do pico |
| `comparacao.py` | ajusta SIR e SEIZ em duas etapas de busca e os compara, descontando a semelhança entre dias vizinhos |
| `graficos.py` | desenha um painel por país (`figura3`) |
| `relatorio.py` | grava as tabelas em CSV e o resumo dos resultados |

## Modelos

| Modelo | Grupos de pessoas | Onde é usado |
|---|---|---|
| SIR | suscetíveis, infectados e recuperados | Pix e Momo |
| SIR com intervenção | os mesmos, com queda do contágio na data da resposta | Pix |
| SEIZ com perda de interesse | suscetíveis, expostos, infectados, céticos e recuperados | Pix e Momo |

"Infectado" é quem está pesquisando ou espalhando o assunto. O dado mede interesse de busca, não crença no boato.

## Como executar

Precisa de Python 3.10 ou mais novo. No Windows, dentro da pasta do projeto:

```powershell
py -3 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
```

| Comando | O que faz |
|---|---|
| `venv\Scripts\python main.py pix` | caso do Pix |
| `venv\Scripts\python main.py momo` | caso da Momo |
| `venv\Scripts\python main.py pix --demo` | teste com dados sintéticos, que não usa CSV |

| Opção | Efeito | Padrão |
|---|---|---|
| `--partidas N` | pontos iniciais sorteados por modelo; menos pontos deixam o teste mais rápido | 30 |
| `--bootstrap N` | repetições para os intervalos de 95%, só no caso do Pix | 200 |
| `--semente N` | semente do sorteio, para repetir o mesmo resultado | 2025 no Pix, 2019 na Momo |
