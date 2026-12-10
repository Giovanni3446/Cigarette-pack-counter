import os

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import csv
import queue
import threading
import tkinter as tk
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, ImageTk

BASE = Path(__file__).parent
PASTA_CLIP = BASE / "modelos" / "clip"
PASTA_OWL = BASE / "modelos" / "owlv2"
PASTA_MARCAS = BASE / "fotos" / "cigarros" / "marcas"
PASTA_TESTE = BASE / "fotos" / "teste"
PASTA_SAIDA = BASE / "resultados"
PASTA_REVISAR = PASTA_SAIDA / "para_revisar"
ARQUIVO_CACHE = BASE / "referencias_cache.pt"

TEXTOS_DETECTOR = ["cigarette pack", "cigarette box"]
TEXTOS_OWL = ["a pack of cigarettes", "a cigarette box"]
CONF_MINIMA = 0.03
CONF_PADRAO = 0.12
LIMIAR_PADRAO = 0.80
LIMIAR_REVISAR = 0.85
TAMANHO_ANALISE = 1280
MAX_CAIXAS = 300
LADO_EXIBICAO = 1800
LADO_RECORTE = 256
EXTENSOES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PROIBIDOS = '\\/:*?"<>|'
VERSAO_CACHE = 2


DISPOSITIVO = "cpu"

CORES = [
    "#d62728",
    "#1f77b4",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
    "#bcbd22",
    "#0b6e4f",
]
COR_DESCONHECIDA = "#666666"
COR_INTEIRA = "#e08a00"


def listar_imagens(pasta):
    return sorted(p for p in pasta.iterdir() if p.suffix.lower() in EXTENSOES)


def ler_imagem(caminho):
    with Image.open(caminho) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def variantes(img):
    saida = [img, ImageOps.mirror(img)]
    for angulo in (90, 180, 270, -20, 20):
        saida.append(img.rotate(angulo, expand=True, fillcolor=(255, 255, 255)))
    for fator in (0.7, 1.3):
        saida.append(ImageEnhance.Brightness(img).enhance(fator))
    larg, alt = img.size
    saida.append(img.crop((int(larg * 0.1), int(alt * 0.1), int(larg * 0.9), int(alt * 0.9))))
    saida.append(img.crop((int(larg * 0.2), int(alt * 0.2), int(larg * 0.8), int(alt * 0.8))))

    for lado in (64, 112):
        escala = lado / max(larg, alt)
        pequeno = img.resize(
            (max(8, int(larg * escala)), max(8, int(alt * escala))), Image.BILINEAR
        )
        saida.append(pequeno.resize((larg, alt), Image.BILINEAR))
    saida.append(img.filter(ImageFilter.GaussianBlur(max(1, max(larg, alt) // 150))))
    return saida


def reduzir(img, lado=LADO_RECORTE):
    copia = img.copy()
    copia.thumbnail((lado, lado))
    return copia


def carregar_fonte(tamanho):
    for nome in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            continue
    return ImageFont.load_default()


def cor_da_marca(marca):
    if marca == "DESCONHECIDA":
        return COR_DESCONHECIDA
    return CORES[sum(map(ord, marca)) % len(CORES)]


def nms(caixas, notas, limite_iou=0.5):
    if not caixas:
        return []
    b = np.array(caixas, dtype=float)
    n = np.array(notas, dtype=float)
    ordem = n.argsort()[::-1]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    manter = []
    while len(ordem):
        i = ordem[0]
        manter.append(int(i))
        resto = ordem[1:]
        if not len(resto):
            break
        xx1 = np.maximum(b[i, 0], b[resto, 0])
        yy1 = np.maximum(b[i, 1], b[resto, 1])
        xx2 = np.minimum(b[i, 2], b[resto, 2])
        yy2 = np.minimum(b[i, 3], b[resto, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (area[i] + area[resto] - inter + 1e-9)
        ordem = resto[iou <= limite_iou]
    return manter


def nome_final(marca, agrupar):
    if agrupar and marca != "DESCONHECIDA":
        return marca.split("(")[0].strip()
    return marca


def ordenar_leitura(dets):
    if not dets:
        return []
    alturas = [d["caixa"][3] - d["caixa"][1] for d in dets]
    linha = max(10.0, float(np.median(alturas)) * 0.6)
    return sorted(dets, key=lambda d: (round(d["caixa"][1] / linha), d["caixa"][0]))


def desenhar_caixas(img, itens, escala, mostrar_nomes=True, destacar=None):
    img = img.copy()
    d = ImageDraw.Draw(img)
    fonte = carregar_fonte(max(11, min(26, img.width // 55)))
    espessura = max(2, img.width // 350)
    for it in itens:
        x1, y1, x2, y2 = [c * escala for c in it["caixa"]]
        cor = COR_INTEIRA if it["inteira"] else cor_da_marca(it["marca"])
        d.rectangle((x1, y1, x2, y2), outline=cor, width=espessura)
        if destacar is not None and it.get("orig") is destacar:
            d.rectangle(
                (x1 - espessura, y1 - espessura, x2 + espessura, y2 + espessura),
                outline="#ffffff",
                width=max(1, espessura // 2),
            )
        if mostrar_nomes:
            nota = "manual" if it.get("manual") else f"{it['nota']:.2f}"
            texto = f"{it['numero']} {it['marca']} {nota}"
        else:
            texto = str(it["numero"])
        caixa_txt = d.textbbox((x1, y1), texto, font=fonte)
        d.rectangle(caixa_txt, fill=cor)
        d.text((x1, y1), texto, fill="#ffffff", font=fonte)
    return img


def salvar_csv_total(caminho, linhas_fotos, total):
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["foto", "marca", "quantidade"])
        for nome, contagem in linhas_fotos:
            for marca, qtd in contagem.most_common():
                w.writerow([nome, marca, qtd])
        for marca, qtd in total.most_common():
            w.writerow(["TOTAL GERAL", marca, qtd])
        w.writerow(["TOTAL GERAL", "(todas as marcas)", sum(total.values())])


class Motor:
    def __init__(self):
        self.aviso = print
        self.nome_detector = "-"
        self.owl_modelo = None
        self.trava = threading.Lock()
        self.indices = {}

    def carregar(self):
        global torch, CLIPModel, CLIPProcessor, YOLOWorld, DISPOSITIVO
        self.aviso("Carregando bibliotecas (pode levar 1-2 minutos)...")
        import torch
        from transformers import CLIPModel, CLIPProcessor
        from ultralytics import YOLOWorld

        DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"

        self.owl_modelo = None
        if PASTA_OWL.exists():
            self.aviso("Carregando o detector OWLv2...")
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            self.owl_proc = Owlv2Processor.from_pretrained(str(PASTA_OWL))
            self.owl_modelo = (
                Owlv2ForObjectDetection.from_pretrained(str(PASTA_OWL)).to(DISPOSITIVO).eval()
            )
            self.nome_detector = "OWLv2"
        else:
            self.aviso("Carregando o detector YOLO-World...")
            self.detector = YOLOWorld("yolov8s-worldv2.pt")
            self.detector.set_classes(TEXTOS_DETECTOR)
            self.nome_detector = "YOLO-World"

        self.aviso("Carregando o CLIP...")
        if not PASTA_CLIP.exists():
            raise FileNotFoundError(
                f"Pasta do CLIP não encontrada:\n{PASTA_CLIP}\n\n"
                "Ela deve ficar ao lado do programa (modelos/clip)."
            )
        self.clip = CLIPModel.from_pretrained(str(PASTA_CLIP)).to(DISPOSITIVO).eval()
        self.proc = CLIPProcessor.from_pretrained(str(PASTA_CLIP))

        self.aviso("Lendo as fotos de referência das marcas (na 1ª vez demora)...")
        self.ref_vetores, self.ref_rotulos = self.carregar_referencias()
        self.indices = {}
        for i, marca in enumerate(self.ref_rotulos):
            self.indices.setdefault(marca, []).append(i)

    def embedding(self, imagens_pil):
        partes = []
        for i in range(0, len(imagens_pil), 32):
            entradas = self.proc(images=imagens_pil[i : i + 32], return_tensors="pt").to(
                DISPOSITIVO
            )
            with torch.no_grad():
                saida = self.clip.get_image_features(**entradas)
            if not torch.is_tensor(saida):
                saida = saida.pooler_output
            partes.append(torch.nn.functional.normalize(saida, dim=-1))
        return torch.cat(partes)

    def carregar_referencias(self):
        if not PASTA_MARCAS.exists():
            raise FileNotFoundError(f"Pasta não encontrada: {PASTA_MARCAS}")
        arquivos = []
        for pasta in sorted(p for p in PASTA_MARCAS.iterdir() if p.is_dir()):
            for foto in listar_imagens(pasta):
                arquivos.append((pasta.name, foto))
        if not arquivos:
            raise FileNotFoundError(
                f"Nenhuma foto de referência em {PASTA_MARCAS}\n"
                "Use uma subpasta por marca, com a foto dentro."
            )

        assinatura = [VERSAO_CACHE] + [
            (m, str(f.relative_to(BASE)), f.stat().st_mtime, f.stat().st_size) for m, f in arquivos
        ]
        if ARQUIVO_CACHE.exists():
            try:
                cache = torch.load(ARQUIVO_CACHE, map_location="cpu")
                if cache["assinatura"] == assinatura:
                    return cache["vetores"].to(DISPOSITIVO), cache["rotulos"]
            except Exception:
                pass

        vetores, rotulos = [], []
        for marca, foto in arquivos:
            img = ler_imagem(foto)
            versoes = variantes(img)
            vetores.append(self.embedding(versoes))
            rotulos.extend([marca] * len(versoes))
        vetores = torch.cat(vetores)
        torch.save(
            {"assinatura": assinatura, "vetores": vetores.cpu(), "rotulos": rotulos}, ARQUIVO_CACHE
        )
        return vetores, rotulos

    def adicionar_referencia(self, marca, imagem):
        imagem = imagem.convert("RGB")
        novos = self.embedding(variantes(imagem))
        pasta = PASTA_MARCAS / marca
        pasta.mkdir(parents=True, exist_ok=True)
        imagem.save(pasta / f"ref_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg", quality=95)
        with self.trava:
            inicio = len(self.ref_rotulos)
            self.ref_vetores = torch.cat([self.ref_vetores, novos.to(self.ref_vetores.device)])
            self.ref_rotulos.extend([marca] * len(novos))
            self.indices.setdefault(marca, []).extend(range(inicio, inicio + len(novos)))

    def _detectar_owl(self, img, deslocamento, caixas, notas):
        ox, oy = deslocamento

        texto = self.owl_proc.tokenizer(
            TEXTOS_OWL, padding="max_length", max_length=16, truncation=True, return_tensors="pt"
        )
        imagem = self.owl_proc.image_processor(images=img, return_tensors="pt")
        with torch.no_grad():
            saida = self.owl_modelo(
                input_ids=texto["input_ids"].to(DISPOSITIVO),
                attention_mask=texto["attention_mask"].to(DISPOSITIVO),
                pixel_values=imagem["pixel_values"].to(DISPOSITIVO),
            )

        pontos = torch.sigmoid(saida.logits[0]).max(dim=-1).values
        cx, cy, w, h = saida.pred_boxes[0].unbind(-1)
        lado = max(img.size)
        x1, y1 = (cx - w / 2) * lado, (cy - h / 2) * lado
        x2, y2 = (cx + w / 2) * lado, (cy + h / 2) * lado
        melhores = pontos.argsort(descending=True)[:500]
        for k in melhores.tolist():
            if float(pontos[k]) < CONF_MINIMA:
                break
            caixas.append(
                (float(x1[k]) + ox, float(y1[k]) + oy, float(x2[k]) + ox, float(y2[k]) + oy)
            )
            notas.append(float(pontos[k]))

    def _detectar_pedaco(self, img, deslocamento, caixas, notas):
        if self.owl_modelo is not None:
            self._detectar_owl(img, deslocamento, caixas, notas)
            return
        ox, oy = deslocamento
        r = self.detector.predict(
            img,
            conf=CONF_MINIMA,
            iou=0.5,
            imgsz=TAMANHO_ANALISE,
            agnostic_nms=True,
            max_det=500,
            verbose=False,
        )[0]
        for (x1, y1, x2, y2), c in zip(
            r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()
        ):
            caixas.append((x1 + ox, y1 + oy, x2 + ox, y2 + oy))
            notas.append(float(c))

    def detectar(self, img, blocos):
        caixas, notas = [], []
        self._detectar_pedaco(img, (0, 0), caixas, notas)
        if blocos > 1:
            larg, alt = img.size
            pw, ph = larg / blocos, alt / blocos
            for i in range(blocos):
                for j in range(blocos):
                    x1 = max(0, int((j - 0.15) * pw))
                    y1 = max(0, int((i - 0.15) * ph))
                    x2 = min(larg, int((j + 1.15) * pw))
                    y2 = min(alt, int((i + 1.15) * ph))
                    self._detectar_pedaco(img.crop((x1, y1, x2, y2)), (x1, y1), caixas, notas)

        manter = nms(caixas, notas, 0.5)
        achados = []
        for k in manter:
            x1, y1, x2, y2 = caixas[k]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.width, x2), min(img.height, y2)
            if x2 - x1 < 15 or y2 - y1 < 15:
                continue
            achados.append({"caixa": (x1, y1, x2, y2), "score": notas[k], "inteira": False})
        achados.sort(key=lambda a: -a["score"])
        achados = achados[:MAX_CAIXAS]
        if not achados:
            achados.append({"caixa": (0, 0, img.width, img.height), "score": 1.0, "inteira": True})
        return achados

    def pontuar(self, recortes, achados):
        emb = self.embedding(recortes)
        with self.trava:
            sims = emb @ self.ref_vetores.T
            marcas = list(self.indices.keys())
            por_marca = torch.stack(
                [sims[:, self.indices[m]].max(dim=1).values for m in marcas], dim=1
            )
        por_marca = por_marca.cpu().numpy()
        for k, a in enumerate(achados):
            ordem = por_marca[k].argsort()[::-1]
            a["palpite"], a["nota"] = marcas[ordem[0]], float(por_marca[k][ordem[0]])
            if len(ordem) > 1:
                a["palpite2"], a["nota2"] = marcas[ordem[1]], float(por_marca[k][ordem[1]])
            else:
                a["palpite2"], a["nota2"] = "-", 0.0

    def classificar(self, img, achados):
        recortes = []
        for a in achados:
            x1, y1, x2, y2 = a["caixa"]
            fx, fy = (x2 - x1) * 0.03, (y2 - y1) * 0.03
            recortes.append(
                img.crop(
                    (
                        max(0, x1 - fx),
                        max(0, y1 - fy),
                        min(img.width, x2 + fx),
                        min(img.height, y2 + fy),
                    )
                )
            )
        self.pontuar(recortes, achados)
        for a, r in zip(achados, recortes):
            a["recorte"] = reduzir(r)
        return achados

    def analisar(self, img, blocos):
        achados = self.detectar(img, blocos)
        return self.classificar(img, achados)

    def reclassificar(self, achados):
        if achados:
            self.pontuar([a["recorte"] for a in achados], achados)


class App:
    def __init__(self, root):
        self.root = root
        self.motor = Motor()
        self.fila = queue.Queue()
        self.trabalhos = queue.Queue()
        self.fotos = []
        self.atual = None
        self.pendentes = 0
        self.foto_tk = None
        self.escala = 1.0
        self.desloc = (0, 0)
        self.destacado = None
        self.pronto = False

        root.title("Contador de maços de cigarro")
        root.geometry("1380x820")

        topo = tk.Frame(root)
        topo.pack(fill="x", padx=10, pady=(10, 4))
        self.btn_add = tk.Button(
            topo,
            text="Adicionar fotos",
            font=("Arial", 12),
            command=self.adicionar_fotos,
            state="disabled",
        )
        self.btn_add.pack(side="left")
        self.btn_limpar = tk.Button(
            topo, text="Limpar tudo", font=("Arial", 12), command=self.limpar_tudo, state="disabled"
        )
        self.btn_limpar.pack(side="left", padx=(8, 0))
        self.btn_reclass = tk.Button(
            topo,
            text="Reclassificar tudo",
            font=("Arial", 12),
            command=self.reclassificar_tudo,
            state="disabled",
        )
        self.btn_reclass.pack(side="left", padx=(8, 0))
        self.btn_salvar = tk.Button(
            topo, text="Salvar resultado", font=("Arial", 12), command=self.salvar, state="disabled"
        )
        self.btn_salvar.pack(side="left", padx=(8, 0))
        self.status = tk.Label(topo, text="Iniciando...", font=("Arial", 11))
        self.status.pack(side="left", padx=12)

        ctrl = tk.Frame(root)
        ctrl.pack(fill="x", padx=10, pady=(0, 6))
        self.var_conf = tk.DoubleVar(value=CONF_PADRAO)
        self.var_limiar = tk.DoubleVar(value=LIMIAR_PADRAO)
        self.var_agrupar = tk.BooleanVar(value=False)
        self.var_nomes = tk.BooleanVar(value=True)
        self.var_blocos = tk.BooleanVar(value=False)
        self.var_inteira = tk.BooleanVar(value=True)
        self.txt_conf = tk.StringVar()
        self.txt_limiar = tk.StringVar()

        tk.Label(ctrl, textvariable=self.txt_conf, width=24, anchor="w").pack(side="left")
        ttk.Scale(
            ctrl,
            from_=CONF_MINIMA,
            to=0.6,
            variable=self.var_conf,
            length=130,
            command=lambda v: self.atualizar(),
        ).pack(side="left")
        tk.Label(ctrl, textvariable=self.txt_limiar, width=22, anchor="w").pack(
            side="left", padx=(15, 0)
        )
        ttk.Scale(
            ctrl,
            from_=0.5,
            to=1.0,
            variable=self.var_limiar,
            length=130,
            command=lambda v: self.atualizar(),
        ).pack(side="left")
        tk.Checkbutton(
            ctrl, text="Agrupar por marca", variable=self.var_agrupar, command=self.atualizar
        ).pack(side="left", padx=(15, 0))
        tk.Checkbutton(
            ctrl, text="Mostrar nomes", variable=self.var_nomes, command=self.atualizar
        ).pack(side="left")
        tk.Checkbutton(
            ctrl,
            text="Foto inteira se nada for achado",
            variable=self.var_inteira,
            command=self.atualizar,
        ).pack(side="left")

        ctrl2 = tk.Frame(root)
        ctrl2.pack(fill="x", padx=10, pady=(0, 6))
        tk.Checkbutton(
            ctrl2,
            text="Muitos maços / pilha (busca em blocos, mais lento - vale para as fotos "
            "adicionadas DEPOIS de marcar)",
            variable=self.var_blocos,
        ).pack(side="left")

        corpo = tk.Frame(root)
        corpo.pack(fill="both", expand=True, padx=10, pady=(0, 4))
        self.lista = tk.Listbox(corpo, width=30, exportselection=False, font=("Arial", 10))
        self.lista.pack(side="left", fill="y", padx=(0, 8))
        self.lista.bind("<<ListboxSelect>>", self.ao_escolher_na_lista)
        self.canvas = tk.Canvas(corpo, bg="#222222", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.desenhar())
        self.canvas.bind("<Button-1>", self.ao_clicar)
        self.txt = tk.Text(corpo, width=44, font=("Consolas", 11), state="disabled")
        self.txt.pack(side="right", fill="y", padx=(8, 0))

        rodape = tk.Frame(root)
        rodape.pack(fill="x", padx=10, pady=(0, 8))
        self.lbl_detalhe = tk.Label(
            rodape,
            text="Clique em um maço na foto para ver os detalhes dele.",
            anchor="w",
            font=("Arial", 10),
            fg="#333333",
        )
        self.lbl_detalhe.pack(fill="x")
        linha = tk.Frame(rodape)
        linha.pack(fill="x", pady=(4, 0))
        tk.Label(linha, text="Marca correta:", font=("Arial", 10)).pack(side="left")
        self.var_corrigir = tk.StringVar()
        self.combo = ttk.Combobox(linha, textvariable=self.var_corrigir, width=40)
        self.combo.pack(side="left", padx=6)
        self.btn_corrigir = tk.Button(
            linha, text="Só corrigir", command=lambda: self.corrigir(False), state="disabled"
        )
        self.btn_corrigir.pack(side="left", padx=(0, 6))
        self.btn_aprender = tk.Button(
            linha,
            text="Corrigir e APRENDER (salva como referência)",
            command=lambda: self.corrigir(True),
            state="disabled",
        )
        self.btn_aprender.pack(side="left")

        self.atualizar_rotulos()

        def avisar(texto):
            print(texto)
            self.fila.put((self.mudar_status, texto))

        self.motor.aviso = avisar

        self.checar_fila()
        self.em_segundo_plano(self.motor.carregar, self.ao_carregar)

    def mudar_status(self, texto):
        self.status.config(text=texto)

    def em_segundo_plano(self, tarefa, ao_terminar):
        def trabalho():
            try:
                r = tarefa()
            except Exception as erro:
                traceback.print_exc()
                r = erro
            self.fila.put((ao_terminar, r))

        threading.Thread(target=trabalho, daemon=True).start()

    def checar_fila(self):
        try:
            while True:
                funcao, resultado = self.fila.get_nowait()
                funcao(resultado)
        except queue.Empty:
            pass
        self.root.after(100, self.checar_fila)

    def atualizar_rotulos(self):
        self.txt_conf.set(f"Confiança da caixa: {self.var_conf.get():.2f}")
        self.txt_limiar.set(f"Limiar da marca: {self.var_limiar.get():.2f}")

    def ao_carregar(self, resultado):
        if isinstance(resultado, Exception):
            self.status.config(text="Erro ao carregar")
            messagebox.showerror("Erro ao carregar", str(resultado))
            return
        self.pronto = True
        for b in (self.btn_add, self.btn_limpar, self.btn_reclass, self.btn_salvar):
            b.config(state="normal")
        self.combo["values"] = sorted(self.motor.indices.keys())
        self.status.config(
            text=f"Pronto. {len(self.motor.indices)} marcas | detector: {self.motor.nome_detector}"
        )
        threading.Thread(target=self.trabalhador, daemon=True).start()

    def adicionar_fotos(self):
        caminhos = filedialog.askopenfilenames(
            title="Escolha uma ou várias fotos",
            initialdir=str(PASTA_TESTE if PASTA_TESTE.exists() else BASE),
            filetypes=[("Imagens", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if not caminhos:
            return
        ja = {f["caminho"] for f in self.fotos}
        blocos = 3 if self.var_blocos.get() else 1
        novas = 0
        for c in caminhos:
            caminho = Path(c)
            if caminho in ja:
                continue
            foto = {
                "caminho": caminho,
                "nome": caminho.name,
                "blocos": blocos,
                "achados": None,
                "visiveis": [],
                "exib": None,
                "larg": 1,
                "alt": 1,
                "erro": None,
                "cancelada": False,
            }
            self.fotos.append(foto)
            self.trabalhos.put(foto)
            novas += 1
        if novas:
            self.pendentes += novas
            if self.atual is None:
                self.atual = 0
            self.status.config(text=f"Analisando... faltam {self.pendentes} foto(s)")
            self.atualizar()

    def trabalhador(self):
        while True:
            foto = self.trabalhos.get()
            if foto["cancelada"]:
                continue
            self.fila.put((self.mudar_status, f"Analisando {foto['nome']}..."))
            try:
                img = ler_imagem(foto["caminho"])
                achados = self.motor.analisar(img, foto["blocos"])
                exib = img.copy()
                exib.thumbnail((LADO_EXIBICAO, LADO_EXIBICAO))
                foto["larg"], foto["alt"], foto["exib"] = img.width, img.height, exib
                self.fila.put((self.ao_analisada, (foto, achados, None)))
            except Exception as erro:
                traceback.print_exc()
                self.fila.put((self.ao_analisada, (foto, None, erro)))

    def ao_analisada(self, dados):
        foto, achados, erro = dados
        if foto["cancelada"]:
            return
        self.pendentes = max(0, self.pendentes - 1)
        if erro is not None:
            foto["erro"] = str(erro)
            messagebox.showerror("Erro", f"{foto['nome']}:\n{erro}")
        else:
            foto["achados"] = achados
        if self.pendentes:
            self.status.config(text=f"Analisando... faltam {self.pendentes} foto(s)")
        else:
            feitas = sum(1 for f in self.fotos if f["achados"] is not None)
            self.status.config(text=f"Pronto. {feitas} foto(s) analisada(s). Confira as caixas.")
        self.atualizar()

    def limpar_tudo(self):
        if self.fotos and not messagebox.askyesno(
            "Limpar tudo", "Remover todas as fotos da lista?"
        ):
            return
        for f in self.fotos:
            f["cancelada"] = True
        self.fotos = []
        self.atual = None
        self.destacado = None
        self.pendentes = 0
        self.status.config(text="Lista limpa.")
        self.atualizar()

    def reclassificar_tudo(self):
        analisadas = [f for f in self.fotos if f["achados"] is not None]
        if not analisadas:
            return
        self.status.config(text="Reclassificando as marcas de todas as fotos...")

        def tarefa():
            for f in analisadas:
                self.motor.reclassificar(f["achados"])

        self.em_segundo_plano(tarefa, self.ao_reclassificar)

    def ao_reclassificar(self, resultado):
        if isinstance(resultado, Exception):
            messagebox.showerror("Erro", str(resultado))
            return
        self.status.config(text="Marcas refeitas com as referências atuais.")
        self.atualizar()

    def foto_atual(self):
        if self.atual is not None and 0 <= self.atual < len(self.fotos):
            return self.fotos[self.atual]
        return None

    def calcular_visiveis(self, foto):
        achados = foto["achados"]
        if achados is None:
            return []
        reais = [a for a in achados if not a["inteira"]]
        if reais:
            escolhidos = [a for a in reais if a["score"] >= self.var_conf.get()]
        elif self.var_inteira.get():
            escolhidos = list(achados)
        else:
            escolhidos = []
        itens = []
        for a in ordenar_leitura(escolhidos):
            if a.get("corrigida"):
                marca = a["corrigida"]
            else:
                marca = a["palpite"] if a["nota"] >= self.var_limiar.get() else "DESCONHECIDA"
            itens.append(
                {
                    **a,
                    "marca": nome_final(marca, self.var_agrupar.get()),
                    "manual": bool(a.get("corrigida")),
                    "orig": a,
                }
            )
        for n, it in enumerate(itens, start=1):
            it["numero"] = n
        return itens

    def atualizar(self):
        self.atualizar_rotulos()
        for f in self.fotos:
            f["visiveis"] = self.calcular_visiveis(f)
        self.atualizar_lista()
        self.desenhar()
        self.atualizar_texto()

    def atualizar_lista(self):
        self.lista.delete(0, "end")
        for f in self.fotos:
            if f["erro"]:
                estado = "ERRO"
            elif f["achados"] is None:
                estado = "aguardando..."
            else:
                estado = f"{len(f['visiveis'])} maço(s)"
            self.lista.insert("end", f"{f['nome'][:22]}  [{estado}]")
        if self.atual is not None and self.atual < len(self.fotos):
            self.lista.selection_set(self.atual)

    def atualizar_texto(self):
        analisadas = [f for f in self.fotos if f["achados"] is not None]
        total = Counter()
        for f in analisadas:
            total.update(it["marca"] for it in f["visiveis"])
        linhas = [f"TOTAL GERAL ({len(analisadas)} foto(s)): {sum(total.values())} maço(s)", ""]
        linhas += [f"{qtd:>4} x {marca}" for marca, qtd in total.most_common()]

        f = self.foto_atual()
        if f is not None:
            linhas += ["", "-" * 40, f"Foto atual: {f['nome']}"]
            if f["erro"]:
                linhas += [f"ERRO: {f['erro']}"]
            elif f["achados"] is None:
                linhas += ["Aguardando análise..."]
            else:
                cont = Counter(it["marca"] for it in f["visiveis"])
                linhas += [f"  {len(f['visiveis'])} maço(s) nesta foto"]
                linhas += [f"  {qtd:>3} x {marca}" for marca, qtd in cont.most_common()]
                achou = [a for a in f["achados"] if not a["inteira"]]
                if not achou:
                    linhas += [
                        "",
                        f"O detector ({self.motor.nome_detector}) NAO achou caixas.",
                        (
                            "Foi usada a foto inteira como 1 maço."
                            if f["visiveis"]
                            else "Marque 'Foto inteira...' para contar 1."
                        ),
                    ]
                else:
                    linhas += [
                        "",
                        f"Detector: {self.motor.nome_detector}",
                        f"Caixas achadas: {len(achou)}",
                        f"Mostradas (confiança >= {self.var_conf.get():.2f}): {len(f['visiveis'])}",
                    ]
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", "\n".join(linhas))
        self.txt.config(state="disabled")

    def desenhar(self):
        self.canvas.delete("all")
        w, h = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        f = self.foto_atual()
        if f is None or f["achados"] is None:
            msg = "Clique em 'Adicionar fotos'" if f is None else "Analisando esta foto..."
            self.canvas.create_text(w // 2, h // 2, text=msg, fill="#aaaaaa", font=("Arial", 14))
            return
        self.escala = min(w / f["larg"], h / f["alt"])
        tam = (max(1, int(f["larg"] * self.escala)), max(1, int(f["alt"] * self.escala)))
        base = f["exib"].resize(tam, Image.LANCZOS)
        marcada = desenhar_caixas(
            base, f["visiveis"], self.escala, self.var_nomes.get(), self.destacado
        )
        self.foto_tk = ImageTk.PhotoImage(marcada)
        self.desloc = ((w - tam[0]) // 2, (h - tam[1]) // 2)
        self.canvas.create_image(self.desloc[0], self.desloc[1], image=self.foto_tk, anchor="nw")

    def ao_escolher_na_lista(self, evento):
        sel = self.lista.curselection()
        if sel:
            self.atual = sel[0]
            self.destacar(None)
            self.desenhar()
            self.atualizar_texto()

    def destacar(self, orig):
        self.destacado = orig
        estado = "normal" if orig is not None else "disabled"
        self.btn_corrigir.config(state=estado)
        self.btn_aprender.config(state=estado)
        if orig is None:
            self.lbl_detalhe.config(text="Clique em um maço na foto para ver os detalhes dele.")

    def ao_clicar(self, evento):
        f = self.foto_atual()
        if f is None or not f["visiveis"]:
            return
        x = (evento.x - self.desloc[0]) / self.escala
        y = (evento.y - self.desloc[1]) / self.escala
        dentro = [
            it
            for it in f["visiveis"]
            if it["caixa"][0] <= x <= it["caixa"][2] and it["caixa"][1] <= y <= it["caixa"][3]
        ]
        if not dentro:
            self.destacar(None)
        else:
            it = min(
                dentro,
                key=lambda i: (i["caixa"][2] - i["caixa"][0]) * (i["caixa"][3] - i["caixa"][1]),
            )
            self.destacar(it["orig"])
            self.var_corrigir.set(it["marca"] if it["marca"] != "DESCONHECIDA" else it["palpite"])
            margem = it["nota"] - it["nota2"]
            manual = "  |  CORRIGIDO MANUALMENTE" if it["manual"] else ""
            self.lbl_detalhe.config(
                text=(
                    f"Maço {it['numero']}: {it['marca']}  |  1ª opção: {it['palpite']} ({it['nota']:.3f})"
                    f"  |  2ª opção: {it['palpite2']} ({it['nota2']:.3f})  |  margem: {margem:.3f}"
                    f"  |  caixa: {it['score']:.2f}{manual}"
                )
            )
        self.desenhar()

    def corrigir(self, aprender):
        orig = self.destacado
        if orig is None:
            return
        marca = self.var_corrigir.get().strip()
        if not marca or any(c in marca for c in PROIBIDOS):
            messagebox.showwarning(
                "Nome inválido", "Escolha ou digite o nome da marca " '(sem  \\ / : * ? " < > | ).'
            )
            return
        orig["corrigida"] = marca
        if aprender:
            try:
                self.motor.adicionar_referencia(marca, orig["recorte"])
            except Exception as erro:
                traceback.print_exc()
                messagebox.showerror("Erro", str(erro))
                return
            self.combo["values"] = sorted(self.motor.indices.keys())
            self.status.config(
                text=f"Aprendido: nova referência em '{marca}'. "
                "Clique em 'Reclassificar tudo' para aplicar nas outras fotos."
            )
        else:
            self.status.config(text=f"Maço corrigido para '{marca}' (só nesta contagem).")
        self.atualizar()

    def salvar(self):
        analisadas = [f for f in self.fotos if f["achados"] is not None]
        if not analisadas:
            messagebox.showinfo("Aviso", "Adicione e analise fotos primeiro.")
            return
        PASTA_SAIDA.mkdir(exist_ok=True)
        PASTA_REVISAR.mkdir(parents=True, exist_ok=True)
        self.status.config(text="Salvando...")
        self.root.update_idletasks()
        linhas, total = [], Counter()
        for f in analisadas:
            nome = f["caminho"].stem
            original = ler_imagem(f["caminho"])
            desenhar_caixas(original, f["visiveis"], 1.0, self.var_nomes.get()).save(
                PASTA_SAIDA / f"marcado_{nome}.jpg", quality=92
            )
            cont = Counter(it["marca"] for it in f["visiveis"])
            linhas.append((f["nome"], cont))
            total.update(cont)
            for it in f["visiveis"]:
                if it["nota"] < LIMIAR_REVISAR and not it["manual"]:
                    it["recorte"].save(
                        PASTA_REVISAR
                        / f"{nome}_{it['numero']}_{it['palpite']}_{it['nota']:.2f}.jpg"
                    )
        arquivo = PASTA_SAIDA / f"contagem_{datetime.now():%Y%m%d_%H%M%S}.csv"
        salvar_csv_total(arquivo, linhas, total)
        self.status.config(text=f"Salvo em {PASTA_SAIDA}  ({arquivo.name})")


if __name__ == "__main__":
    janela = tk.Tk()
    App(janela)
    janela.mainloop()
