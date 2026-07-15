# 🌊 Wave Counter

**Detecção de ondas e sets em tempo real a partir de vídeo gravado na mão, usando visão computacional clássica — sem modelo de ML.**

Previsões de surf dizem o que o mar *deveria* estar fazendo. Não dizem o que ele está fazendo *agora*, no seu pico. O Wave Counter aponta uma câmera pro mar e responde as perguntas que o surfista realmente faz: quantas ondas por set, quanto tempo entre sets, e — a mais prática — quando é a calmaria pra remar pra fora?

<!-- Substituir pelo GIF de demo: -->
<!-- ![demo](docs/demo.gif) -->

## Por que é mais difícil do que parece

Contar espuma com câmera fixa é problema de tutorial. Mas usuário de verdade segura o **celular na mão** — e o tremor da câmera desloca a região de análise em relação à cena, transformando água calma em falsas detecções de onda.

Este projeto resolve isso com **compensação de ROI por fluxo óptico**: pontos de referência estáveis (costa, horizonte, prédios — tudo *exceto* a água) são rastreados com fluxo óptico Lucas-Kanade. Se as referências se moveram, foi a câmera que se moveu — então a região de interesse é realinhada frame a frame, ficando "colada" na zona de arrebentação real. Frames com tremor acima do limite são descartados da medição sem zerar o estado do detector, e o overlay avisa o usuário pra segurar firme.

Em testes de estresse sintéticos (tremor senoidal de ±6px + ruído ao longo de 1.400 frames), a ROI desviou apenas 3px e a contagem de ondas/sets permaneceu exata.

## Como funciona

```
vídeo/webcam ──► estabilizador (fluxo óptico) ──► máscara HSV de espuma ──► série temporal de espuma
                 (Lucas-Kanade, deslocamento         (ROI, calibrável           │
                  mediano, gate de tremor)            ao vivo)                   ▼
                                                        detector com histerese ──► segmentação de sets
                                                        (foam_on / foam_off)        (gap de silêncio)
```

1. **Seleção de ROI** — o usuário desenha um retângulo sobre a zona de arrebentação.
2. **Estabilização** — features rastreadas *fora* da ROI estimam o movimento global da câmera (deslocamento mediano, robusto a outliers como pássaros ou pessoas); a ROI é realinhada a cada frame.
3. **Detecção de espuma** — onda quebrando produz espuma branca: baixa saturação, alto brilho em HSV. Uma máscara calibrável ao vivo (`cv2.inRange` + abertura morfológica) mede a cobertura de espuma dentro da ROI.
4. **Contagem de ondas** — a % de espuma vira uma série temporal suavizada; um detector com histerese (thresholds separados de ON/OFF + intervalo mínimo) conta ondas sem duplicar espuma residual.
5. **Segmentação de sets** — silêncios longos entre ondas fecham um set, gerando ondas-por-set e intervalo médio entre sets.

## Como rodar

```bash
pip install opencv-python numpy

python wave_counter.py --source praia.mp4          # arquivo de vídeo
python wave_counter.py --source 0                  # webcam
python wave_counter.py --source praia.mp4 --csv out.csv
```

Desenhe a ROI sobre a zona de arrebentação (ENTER confirma), depois ajuste os trackbars HSV até a máscara acender só na espuma (`c` alterna a visão da máscara — o `V min` é o que mais muda conforme a luz).

**Teclas:** `q` sair · `r` redesenhar ROI · `c` alternar máscara · `espaço` pausar

Ao sair, um resumo imprime total de ondas, sets e intervalo médio entre sets. `--csv` exporta a série temporal completa (% de espuma, tremor em px, frames descartados) pra análise offline.

## Decisões de projeto

- **Sem modelo de ML.** Segmentação de espuma por cor é robusta o suficiente pra esse problema, roda em tempo real em CPU e deixa a porta aberta pro mobile. Complexidade tem que ser merecida.
- **Histerese em vez de detecção de picos.** Dois thresholds (`foam_on` > `foam_off`) + intervalo mínimo entre ondas tornam o contador imune a ruído oscilando perto de um threshold único — e funciona online, frame a frame, não só em pós-processamento.
- **Mediana, não média.** Tanto a estimativa de movimento da câmera quanto a métrica de tremor usam medianas, então um track outlier (um pássaro, um pedestre) não sequestra a estabilização.
- **Degradação graciosa.** Frames tremidos demais são excluídos da medição mas nunca zeram o estado do detector; o usuário recebe um aviso de "segure firme" em vez de dados ruins silenciosos.

## Validado até aqui

- ✅ Pipeline completo em vídeo real (contagem bateu com a checagem visual)
- ✅ Segmentação de sets responde corretamente ao parâmetro `set_gap` (intervalo médio de 21s medido em vídeo de teste)
- ✅ Estabilizador mantém a ROI em 3px de desvio sob tremor sintético de ±6px
- ⏳ Validação em campo com vídeo real gravado na mão (próximo passo)

## Roadmap

- **Set gap adaptativo** — aprender o ritmo da sessão pela distribuição dos intervalos, em vez de um threshold fixo de 45s
- **Estabilização assistida por IMU** — no mobile, fundir dados do giroscópio com o fluxo óptico
- **Janela de remada** — prever a próxima calmaria pela periodicidade dos sets e alertar o usuário
- **Replay de sessão** — detectar surfistas nas ondas pra contagem automática de ondas por surfista e extração de clipes

## Stack

Python · OpenCV (fluxo óptico, segmentação HSV, GUI) · NumPy

---

*Construído como protótipo de fim de semana explorando prototipagem rápida de visão computacional — da ideia ao pipeline funcionando em um fim de semana, com o [Claude Code](https://claude.com/claude-code) como pair programmer.*
