from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import sklearn


class MERPipeline:
    def __init__(self, artefacto="modelo_final.joblib", extractors_dir="ECAC_pretrained_extractors"):
        art = joblib.load(artefacto)
        if art.get("sklearn") != sklearn.__version__:        # um pipeline guardado só é garantido na versão que o guardou
            warnings.warn(f"modelo guardado com scikit-learn {art.get('sklearn')}, a correr com {sklearn.__version__}")
        self.pipeline = art["pipeline"]
        self.classes = list(art["classes"])
        self.blocos = {k: tuple(v) for k, v in art["blocos"].items()}
        self.info = {k: v for k, v in art.items() if k != "pipeline"}
        self.extractors_dir = Path(extractors_dir).resolve()
        self._modelos = {}                                   # os modelos pré-treinados carregam-se à primeira utilização

    # ------------------------------------------------------------------ extração
    def _modelo(self, dominio):
        if dominio not in self._modelos:
            if str(self.extractors_dir) not in sys.path:
                sys.path.insert(0, str(self.extractors_dir))
            if dominio == "audio":
                from ecac_extractors.audio import AudioEmbedder as M
            elif dominio == "lyrics":
                from ecac_extractors.lyrics import LyricsEmbedder as M
            else:
                from ecac_extractors.covers import CoverEmbedder as M
            self._modelos[dominio] = M()
        return self._modelos[dominio]

    def embed(self, audio=None, lyrics=None, cover=None):
        """Vetor (1, 4480) = [áudio | letra | capa], com NaN no bloco de cada ficheiro em falta ou ilegível.
        Devolve também a lista dos domínios em falta."""
        x = np.full((1, max(b for _, b in self.blocos.values())), np.nan, dtype=np.float64)
        em_falta = []
        for dominio, caminho in (("audio", audio), ("lyrics", lyrics), ("cover", cover)):
            a, b = self.blocos[dominio]
            try:
                if caminho is None or not Path(caminho).is_file():
                    raise FileNotFoundError(caminho)
                v = np.asarray(self._modelo(dominio)(Path(caminho)), dtype=np.float32).ravel()   # float32, como em 14.2
                if v.shape[0] != b - a or not np.isfinite(v).all():
                    raise ValueError(f"vetor inválido para {dominio}")
                x[0, a:b] = v
            except Exception as erro:                        # um ficheiro em falta não impede a previsão (16.5)
                em_falta.append(dominio)
                self.ultimo_erro = f"{dominio}: {erro!r}"
        return x, em_falta

    # ------------------------------------------------------------------ previsão
    def predict(self, metadata=None, audio=None, lyrics=None, cover=None):
        """metadata é aceite porque a aplicação o envia, mas o modelo final não usa nenhuma coluna de metadados
        (12 e 14.2), por isso não entra na previsão."""
        x, em_falta = self.embed(audio, lyrics, cover)
        if len(em_falta) == 3:
            raise ValueError("Sem áudio, letra nem capa não há nada para classificar.")
        proba = self.pipeline.predict_proba(x)[0]            # fração dos k vizinhos em cada classe
        return {
            "quadrant": str(self.pipeline.predict(x)[0]),
            "confidence": float(proba.max()),
            "probabilities": {str(c): float(p) for c, p in zip(self.pipeline[-1].classes_, proba)},
            "missing": em_falta,
            "embedding": x[0],
        }


_instancia = None

def predict(metadata=None, audio=None, lyrics=None, cover=None, artefacto="modelo_final.joblib",
            extractors_dir="ECAC_pretrained_extractors"):
    """Forma de função, para uma aplicação que espere uma função e não um objeto. Devolve (quadrante, confiança)."""
    global _instancia
    if _instancia is None:
        _instancia = MERPipeline(artefacto, extractors_dir)
    r = _instancia.predict(metadata, audio, lyrics, cover)
    return r["quadrant"], r["confidence"]