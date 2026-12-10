# Contador de Maços de Cigarro por Marca com IA

Programa em Python com interface (Tkinter) que detecta maços de cigarro em fotos, identifica a marca de cada um e soma a contagem de várias fotos.

## Como funciona

- **OWLv2** (ou YOLO-World como alternativa) detecta cada maço sem treinamento.
- **CLIP** compara cada recorte com fotos de referência e escolhe a marca mais parecida.
- É possível corrigir uma marca e salvar o recorte como nova referência (aprendizado).
- Exporta imagens marcadas e um CSV com a contagem por foto e o total geral.

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Estrutura de pastas

```
modelos/clip/                           modelo openai/clip-vit-base-patch32
modelos/owlv2/                          modelo google/owlv2-base-patch16-ensemble
fotos/cigarros/marcas/<MARCA>/foto.jpg  fotos de referência (uma pasta por marca)
resultados/                             saída (imagens marcadas e CSV)
```

Os modelos e as fotos não fazem parte do repositório: baixe os modelos do Hugging Face e coloque nas pastas acima.

## Uso

```bash
python contar_macos.py
```

1. Clique em **Adicionar fotos**.
2. Confira as caixas e as marcas; clique em um maço para ver 1ª e 2ª opção.
3. Corrija marcas erradas com **Corrigir e APRENDER**.
4. Clique em **Salvar resultado**.

## Limitações

- Em pilhas, apenas os maços visíveis são contados.
- Variantes parecidas da mesma marca podem ser confundidas.
- Se duas fotos mostram a mesma pilha, os maços são contados duas vezes.
