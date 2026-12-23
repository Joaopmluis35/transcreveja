(function (global) {
  "use strict";

  /** Textos visíveis: PT por omissão; EN/ES/FR/DE pelo <html lang>. */
  var TR = {
   "en": {
    "Escolher trecho a transcrever": "Choose the part to transcribe",
    "Ficheiro longo — o que queres transcrever?": "Long file — what do you want to transcribe?",
    "Modo de transcrição": "Transcription mode",
    "Ficheiro completo — todo o áudio": "Whole file — all the audio",
    "Só um trecho — escolhe início e fim": "Just a part — choose start and end",
    "Início do trecho": "Start of the part",
    "Fim do trecho": "End of the part",
    "Primeiros 15 min": "First 15 min",
    "Primeiros 30 min": "First 30 min",
    "Primeira hora": "First hour",
    "Em ficheiros muito grandes (500+ MB) o corte pode demorar 1–3 minutos — vês o progresso ao clicar em Transcrever.": "For very large files (500+ MB) cutting can take 1–3 minutes — you'll see the progress after clicking Transcribe.",
    "▶ Ouvir / ver trecho": "▶ Play / watch the part",
    "⏹ Parar": "⏹ Stop",
    "Trecho: ": "Part: ",
    "Este ficheiro passa o limite de ": "This file is over the ",
    " MB para upload de vídeo. Podes escolher «Ficheiro completo» — extraímos só o áudio no browser (rápido) — ou «Só um trecho».": " MB video upload limit. You can choose «Whole file» — we extract just the audio in your browser (fast) — or «Just a part».",
    "Com um trecho escolhido, cortamos no teu dispositivo antes do envio.": "With a part chosen, we cut it on your device before uploading.",
    "Ficheiro completo: extraímos o áudio no browser e enviamos só o som (mais rápido).": "Whole file: we extract the audio in your browser and upload only the sound (faster).",
    "a ler a duração…": "reading the duration…",
    "duração indisponível": "duration unavailable",
    "Nenhum ficheiro selecionado.": "No file selected.",
    "Ajusta o trecho ou escolhe «Ficheiro completo» (extraímos o áudio no browser).": "Adjust the part or choose «Whole file» (we extract the audio in your browser).",
    "Ajusta o início e fim do trecho.": "Adjust the start and end of the part.",
    "A carregar ferramenta de corte (pode demorar em ficheiros grandes)": "Loading the cutting tool (may take a while for large files)",
    "A descarregar motor FFmpeg…": "Downloading the FFmpeg engine…",
    "A cortar no browser… ": "Cutting in your browser… ",
    "A preparar FFmpeg WASM…": "Preparing FFmpeg WASM…",
    "A carregar motor de corte rápido": "Loading the fast cutting engine",
    "WebCodecs indisponível neste browser.": "WebCodecs is not available in this browser.",
    "A analisar vídeo Meet/ecrã (ficheiros grandes demoram)": "Analysing Meet/screen video (large files take longer)",
    "A abrir o vídeo para cortar": "Opening the video for cutting",
    "A extrair áudio do trecho (rápido)… ": "Extracting the part's audio (fast)… ",
    "A cortar vídeo do trecho (rápido)… ": "Cutting the part's video (fast)… ",
    "Trecho vazio.": "Empty part.",
    "Áudio do trecho pronto (": "Part audio ready (",
    "Vídeo do trecho pronto (": "Part video ready (",
    "A montar o ficheiro para cortar (~": "Loading the file for cutting (~",
    "A cortar o trecho com FFmpeg (~": "Cutting the part with FFmpeg (~",
    " min de áudio)…": " min of audio)…",
    "Trecho FFmpeg vazio.": "Empty FFmpeg part.",
    "Trecho pronto (": "Part ready (",
    "Pré-visualização do vídeo indisponível.": "Video preview unavailable.",
    "O browser não consegue gravar áudio deste vídeo.": "Your browser can't record audio from this video.",
    "Web Audio API indisponível neste browser.": "Web Audio API is not available in this browser.",
    "A gravar áudio do trecho (~": "Recording the part's audio (~",
    " min em tempo real — método lento)…": " min in real time — slow method)…",
    "Falha ao gravar áudio.": "Audio recording failed.",
    "A gravar áudio do trecho… ": "Recording the part's audio… ",
    "A fechar extração do trecho…": "Finishing the part extraction…",
    "Não foi possível posicionar o vídeo no início do trecho (gravações Meet por vezes não permitem salto preciso).": "Couldn't move the video to the start of the part (Meet recordings sometimes don't allow precise seeking).",
    "O início do trecho está demasiado perto do fim do vídeo.": "The start of the part is too close to the end of the video.",
    "Falha ao carregar o vídeo para gravar o áudio.": "Failed to load the video to record its audio.",
    "Falha ao gravar áudio do trecho.": "Failed to record the part's audio.",
    "O áudio do trecho ficou quase vazio (": "The part's audio came out almost empty (",
    " KB) — tipicamente silêncio (falha comum em gravações Meet). ": " KB) — usually silence (a common issue with Meet recordings). ",
    "Clica «Primeiros 15 min», espera a extração FFmpeg terminar, e tenta no Chrome/Edge.": "Click «First 15 min», wait for the FFmpeg extraction to finish, and try in Chrome/Edge.",
    "O áudio extraído no browser parece silêncio (sem energia útil). ": "The audio extracted in your browser seems to be silence. ",
    "Tenta «Só um trecho» (ex.: primeiros 15 min) ou outro browser (Chrome/Edge).": "Try «Just a part» (e.g. first 15 min) or another browser (Chrome/Edge).",
    "A extrair áudio do trecho com FFmpeg…": "Extracting the part's audio with FFmpeg…",
    "FFmpeg falhou — a tentar corte rápido (WebAV)…": "FFmpeg failed — trying fast cutting (WebAV)…",
    "A gravar só o áudio em tempo real (~": "Recording just the audio in real time (~",
    " min). Não feches a página…": " min). Don't close the page…",
    "Não foi possível extrair o áudio deste trecho": "Couldn't extract the audio from this part",
    ". Tenta um trecho ≤ 15 min ou comprime o vídeo antes.": ". Try a part of ≤ 15 min or compress the video first.",
    "O trecho ainda fica com ~": "The part is still ~",
    " MB (limite ": " MB (limit ",
    " MB). Escolhe um trecho mais curto.": " MB). Choose a shorter part.",
    "Corte WebAV falhou — a tentar FFmpeg…": "WebAV cutting failed — trying FFmpeg…",
    "A extrair só o áudio do trecho no browser…": "Extracting just the part's audio in your browser…",
    "A cortar o trecho no browser…": "Cutting the part in your browser…",
    "Não foi possível cortar este trecho no browser": "Couldn't cut this part in your browser",
    ". Tenta Chrome/Edge, um trecho mais curto (estimativa ~": ". Try Chrome/Edge, a shorter part (estimate ~",
    " MB), ou comprime o vídeo antes de enviar.": " MB), or compress the video before uploading.",
    "A ler a duração do vídeo…": "Reading the video duration…",
    "A extrair o áudio no browser (mais rápido que enviar o vídeo inteiro)…": "Extracting the audio in your browser (faster than uploading the whole video)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio.": "Couldn't read the video duration to extract the audio.",
    "Extração de áudio falhou — a enviar o vídeo original (mais lento, mas fiável)…": "Audio extraction failed — uploading the original video (slower but reliable)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio completo.": "Couldn't read the video duration to extract the full audio.",
    "A extrair o áudio no browser (mais rápido que enviar ": "Extracting the audio in your browser (faster than uploading ",
    " MB de vídeo)…": " MB of video)…",
    "A extrair o áudio do ficheiro completo no browser…": "Extracting the audio of the whole file in your browser…",
    "Não foi possível extrair o áudio completo. Tenta «Só um trecho» (ex.: primeiros 15 min).": "Couldn't extract the full audio. Try «Just a part» (e.g. first 15 min).",
    "Trecho inválido — ajusta início e fim.": "Invalid part — adjust start and end.",
    "Não foi possível cortar no browser. Escolhe um trecho mais curto (ex.: primeiros 15 min) ou comprime o vídeo antes de enviar — não enviamos o ficheiro completo.": "Couldn't cut in your browser. Choose a shorter part (e.g. first 15 min) or compress the video before uploading — we don't upload the whole file.",
    "Corte local falhou — a enviar ficheiro (": "Local cutting failed — uploading the file (",
    " MB). O servidor usa só o trecho.": " MB). The server uses only the part."
   },
   "es": {
    "Escolher trecho a transcrever": "Elegir el fragmento a transcribir",
    "Ficheiro longo — o que queres transcrever?": "Archivo largo — ¿qué quieres transcribir?",
    "Modo de transcrição": "Modo de transcripción",
    "Ficheiro completo — todo o áudio": "Archivo completo — todo el audio",
    "Só um trecho — escolhe início e fim": "Solo un fragmento — elige inicio y fin",
    "Início do trecho": "Inicio del fragmento",
    "Fim do trecho": "Fin del fragmento",
    "Primeiros 15 min": "Primeros 15 min",
    "Primeiros 30 min": "Primeros 30 min",
    "Primeira hora": "Primera hora",
    "Em ficheiros muito grandes (500+ MB) o corte pode demorar 1–3 minutos — vês o progresso ao clicar em Transcrever.": "En archivos muy grandes (500+ MB) el corte puede tardar 1–3 minutos — verás el progreso al pulsar Transcribir.",
    "▶ Ouvir / ver trecho": "▶ Escuchar / ver fragmento",
    "⏹ Parar": "⏹ Parar",
    "Trecho: ": "Fragmento: ",
    "Este ficheiro passa o limite de ": "Este archivo supera el límite de ",
    " MB para upload de vídeo. Podes escolher «Ficheiro completo» — extraímos só o áudio no browser (rápido) — ou «Só um trecho».": " MB para subir vídeo. Puedes elegir «Archivo completo» — extraemos solo el audio en el navegador (rápido) — o «Solo un fragmento».",
    "Com um trecho escolhido, cortamos no teu dispositivo antes do envio.": "Con un fragmento elegido, lo cortamos en tu dispositivo antes de enviarlo.",
    "Ficheiro completo: extraímos o áudio no browser e enviamos só o som (mais rápido).": "Archivo completo: extraemos el audio en el navegador y enviamos solo el sonido (más rápido).",
    "a ler a duração…": "leyendo la duración…",
    "duração indisponível": "duración no disponible",
    "Nenhum ficheiro selecionado.": "Ningún archivo seleccionado.",
    "Ajusta o trecho ou escolhe «Ficheiro completo» (extraímos o áudio no browser).": "Ajusta el fragmento o elige «Archivo completo» (extraemos el audio en el navegador).",
    "Ajusta o início e fim do trecho.": "Ajusta el inicio y el fin del fragmento.",
    "A carregar ferramenta de corte (pode demorar em ficheiros grandes)": "Cargando la herramienta de corte (puede tardar con archivos grandes)",
    "A descarregar motor FFmpeg…": "Descargando el motor FFmpeg…",
    "A cortar no browser… ": "Cortando en el navegador… ",
    "A preparar FFmpeg WASM…": "Preparando FFmpeg WASM…",
    "A carregar motor de corte rápido": "Cargando el motor de corte rápido",
    "WebCodecs indisponível neste browser.": "WebCodecs no está disponible en este navegador.",
    "A analisar vídeo Meet/ecrã (ficheiros grandes demoram)": "Analizando vídeo de Meet/pantalla (los archivos grandes tardan)",
    "A abrir o vídeo para cortar": "Abriendo el vídeo para cortar",
    "A extrair áudio do trecho (rápido)… ": "Extrayendo el audio del fragmento (rápido)… ",
    "A cortar vídeo do trecho (rápido)… ": "Cortando el vídeo del fragmento (rápido)… ",
    "Trecho vazio.": "Fragmento vacío.",
    "Áudio do trecho pronto (": "Audio del fragmento listo (",
    "Vídeo do trecho pronto (": "Vídeo del fragmento listo (",
    "A montar o ficheiro para cortar (~": "Montando el archivo para cortar (~",
    "A cortar o trecho com FFmpeg (~": "Cortando el fragmento con FFmpeg (~",
    " min de áudio)…": " min de audio)…",
    "Trecho FFmpeg vazio.": "Fragmento FFmpeg vacío.",
    "Trecho pronto (": "Fragmento listo (",
    "Pré-visualização do vídeo indisponível.": "Vista previa del vídeo no disponible.",
    "O browser não consegue gravar áudio deste vídeo.": "El navegador no puede grabar el audio de este vídeo.",
    "Web Audio API indisponível neste browser.": "Web Audio API no está disponible en este navegador.",
    "A gravar áudio do trecho (~": "Grabando el audio del fragmento (~",
    " min em tempo real — método lento)…": " min en tiempo real — método lento)…",
    "Falha ao gravar áudio.": "Error al grabar el audio.",
    "A gravar áudio do trecho… ": "Grabando el audio del fragmento… ",
    "A fechar extração do trecho…": "Terminando la extracción del fragmento…",
    "Não foi possível posicionar o vídeo no início do trecho (gravações Meet por vezes não permitem salto preciso).": "No se pudo situar el vídeo al inicio del fragmento (las grabaciones de Meet a veces no permiten saltos precisos).",
    "O início do trecho está demasiado perto do fim do vídeo.": "El inicio del fragmento está demasiado cerca del final del vídeo.",
    "Falha ao carregar o vídeo para gravar o áudio.": "Error al cargar el vídeo para grabar el audio.",
    "Falha ao gravar áudio do trecho.": "Error al grabar el audio del fragmento.",
    "O áudio do trecho ficou quase vazio (": "El audio del fragmento quedó casi vacío (",
    " KB) — tipicamente silêncio (falha comum em gravações Meet). ": " KB) — normalmente silencio (fallo habitual en grabaciones de Meet). ",
    "Clica «Primeiros 15 min», espera a extração FFmpeg terminar, e tenta no Chrome/Edge.": "Pulsa «Primeros 15 min», espera a que termine la extracción FFmpeg e inténtalo en Chrome/Edge.",
    "O áudio extraído no browser parece silêncio (sem energia útil). ": "El audio extraído en el navegador parece silencio. ",
    "Tenta «Só um trecho» (ex.: primeiros 15 min) ou outro browser (Chrome/Edge).": "Prueba «Solo un fragmento» (p. ej. primeros 15 min) u otro navegador (Chrome/Edge).",
    "A extrair áudio do trecho com FFmpeg…": "Extrayendo el audio del fragmento con FFmpeg…",
    "FFmpeg falhou — a tentar corte rápido (WebAV)…": "FFmpeg falló — probando el corte rápido (WebAV)…",
    "A gravar só o áudio em tempo real (~": "Grabando solo el audio en tiempo real (~",
    " min). Não feches a página…": " min). No cierres la página…",
    "Não foi possível extrair o áudio deste trecho": "No se pudo extraer el audio de este fragmento",
    ". Tenta um trecho ≤ 15 min ou comprime o vídeo antes.": ". Prueba un fragmento ≤ 15 min o comprime el vídeo antes.",
    "O trecho ainda fica com ~": "El fragmento sigue ocupando ~",
    " MB (limite ": " MB (límite ",
    " MB). Escolhe um trecho mais curto.": " MB). Elige un fragmento más corto.",
    "Corte WebAV falhou — a tentar FFmpeg…": "El corte WebAV falló — probando FFmpeg…",
    "A extrair só o áudio do trecho no browser…": "Extrayendo solo el audio del fragmento en el navegador…",
    "A cortar o trecho no browser…": "Cortando el fragmento en el navegador…",
    "Não foi possível cortar este trecho no browser": "No se pudo cortar este fragmento en el navegador",
    ". Tenta Chrome/Edge, um trecho mais curto (estimativa ~": ". Prueba Chrome/Edge, un fragmento más corto (estimación ~",
    " MB), ou comprime o vídeo antes de enviar.": " MB), o comprime el vídeo antes de enviarlo.",
    "A ler a duração do vídeo…": "Leyendo la duración del vídeo…",
    "A extrair o áudio no browser (mais rápido que enviar o vídeo inteiro)…": "Extrayendo el audio en el navegador (más rápido que enviar el vídeo entero)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio.": "No se pudo leer la duración del vídeo para extraer el audio.",
    "Extração de áudio falhou — a enviar o vídeo original (mais lento, mas fiável)…": "La extracción de audio falló — enviando el vídeo original (más lento, pero fiable)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio completo.": "No se pudo leer la duración del vídeo para extraer el audio completo.",
    "A extrair o áudio no browser (mais rápido que enviar ": "Extrayendo el audio en el navegador (más rápido que enviar ",
    " MB de vídeo)…": " MB de vídeo)…",
    "A extrair o áudio do ficheiro completo no browser…": "Extrayendo el audio del archivo completo en el navegador…",
    "Não foi possível extrair o áudio completo. Tenta «Só um trecho» (ex.: primeiros 15 min).": "No se pudo extraer el audio completo. Prueba «Solo un fragmento» (p. ej. primeros 15 min).",
    "Trecho inválido — ajusta início e fim.": "Fragmento no válido — ajusta inicio y fin.",
    "Não foi possível cortar no browser. Escolhe um trecho mais curto (ex.: primeiros 15 min) ou comprime o vídeo antes de enviar — não enviamos o ficheiro completo.": "No se pudo cortar en el navegador. Elige un fragmento más corto (p. ej. primeros 15 min) o comprime el vídeo antes de enviarlo — no enviamos el archivo completo.",
    "Corte local falhou — a enviar ficheiro (": "El corte local falló — enviando el archivo (",
    " MB). O servidor usa só o trecho.": " MB). El servidor usa solo el fragmento."
   },
   "fr": {
    "Escolher trecho a transcrever": "Choisir l'extrait à transcrire",
    "Ficheiro longo — o que queres transcrever?": "Fichier long — que voulez-vous transcrire ?",
    "Modo de transcrição": "Mode de transcription",
    "Ficheiro completo — todo o áudio": "Fichier complet — tout l'audio",
    "Só um trecho — escolhe início e fim": "Un extrait seulement — choisissez début et fin",
    "Início do trecho": "Début de l'extrait",
    "Fim do trecho": "Fin de l'extrait",
    "Primeiros 15 min": "15 premières min",
    "Primeiros 30 min": "30 premières min",
    "Primeira hora": "Première heure",
    "Em ficheiros muito grandes (500+ MB) o corte pode demorar 1–3 minutos — vês o progresso ao clicar em Transcrever.": "Pour les très gros fichiers (500+ Mo), la découpe peut prendre 1 à 3 minutes — vous verrez la progression en cliquant sur Transcrire.",
    "▶ Ouvir / ver trecho": "▶ Écouter / voir l'extrait",
    "⏹ Parar": "⏹ Arrêter",
    "Trecho: ": "Extrait : ",
    "Este ficheiro passa o limite de ": "Ce fichier dépasse la limite de ",
    " MB para upload de vídeo. Podes escolher «Ficheiro completo» — extraímos só o áudio no browser (rápido) — ou «Só um trecho».": " Mo pour l'envoi de vidéo. Vous pouvez choisir « Fichier complet » — nous extrayons seulement l'audio dans le navigateur (rapide) — ou « Un extrait seulement ».",
    "Com um trecho escolhido, cortamos no teu dispositivo antes do envio.": "Avec un extrait choisi, nous le découpons sur votre appareil avant l'envoi.",
    "Ficheiro completo: extraímos o áudio no browser e enviamos só o som (mais rápido).": "Fichier complet : nous extrayons l'audio dans le navigateur et n'envoyons que le son (plus rapide).",
    "a ler a duração…": "lecture de la durée…",
    "duração indisponível": "durée indisponible",
    "Nenhum ficheiro selecionado.": "Aucun fichier sélectionné.",
    "Ajusta o trecho ou escolhe «Ficheiro completo» (extraímos o áudio no browser).": "Ajustez l'extrait ou choisissez « Fichier complet » (nous extrayons l'audio dans le navigateur).",
    "Ajusta o início e fim do trecho.": "Ajustez le début et la fin de l'extrait.",
    "A carregar ferramenta de corte (pode demorar em ficheiros grandes)": "Chargement de l'outil de découpe (peut prendre du temps pour les gros fichiers)",
    "A descarregar motor FFmpeg…": "Téléchargement du moteur FFmpeg…",
    "A cortar no browser… ": "Découpe dans le navigateur… ",
    "A preparar FFmpeg WASM…": "Préparation de FFmpeg WASM…",
    "A carregar motor de corte rápido": "Chargement du moteur de découpe rapide",
    "WebCodecs indisponível neste browser.": "WebCodecs n'est pas disponible dans ce navigateur.",
    "A analisar vídeo Meet/ecrã (ficheiros grandes demoram)": "Analyse de la vidéo Meet/écran (les gros fichiers prennent du temps)",
    "A abrir o vídeo para cortar": "Ouverture de la vidéo pour la découpe",
    "A extrair áudio do trecho (rápido)… ": "Extraction de l'audio de l'extrait (rapide)… ",
    "A cortar vídeo do trecho (rápido)… ": "Découpe de la vidéo de l'extrait (rapide)… ",
    "Trecho vazio.": "Extrait vide.",
    "Áudio do trecho pronto (": "Audio de l'extrait prêt (",
    "Vídeo do trecho pronto (": "Vidéo de l'extrait prête (",
    "A montar o ficheiro para cortar (~": "Préparation du fichier pour la découpe (~",
    "A cortar o trecho com FFmpeg (~": "Découpe de l'extrait avec FFmpeg (~",
    " min de áudio)…": " min d'audio)…",
    "Trecho FFmpeg vazio.": "Extrait FFmpeg vide.",
    "Trecho pronto (": "Extrait prêt (",
    "Pré-visualização do vídeo indisponível.": "Aperçu de la vidéo indisponible.",
    "O browser não consegue gravar áudio deste vídeo.": "Le navigateur ne peut pas enregistrer l'audio de cette vidéo.",
    "Web Audio API indisponível neste browser.": "Web Audio API n'est pas disponible dans ce navigateur.",
    "A gravar áudio do trecho (~": "Enregistrement de l'audio de l'extrait (~",
    " min em tempo real — método lento)…": " min en temps réel — méthode lente)…",
    "Falha ao gravar áudio.": "Échec de l'enregistrement audio.",
    "A gravar áudio do trecho… ": "Enregistrement de l'audio de l'extrait… ",
    "A fechar extração do trecho…": "Fin de l'extraction de l'extrait…",
    "Não foi possível posicionar o vídeo no início do trecho (gravações Meet por vezes não permitem salto preciso).": "Impossible de placer la vidéo au début de l'extrait (les enregistrements Meet ne permettent parfois pas un saut précis).",
    "O início do trecho está demasiado perto do fim do vídeo.": "Le début de l'extrait est trop proche de la fin de la vidéo.",
    "Falha ao carregar o vídeo para gravar o áudio.": "Échec du chargement de la vidéo pour enregistrer l'audio.",
    "Falha ao gravar áudio do trecho.": "Échec de l'enregistrement de l'audio de l'extrait.",
    "O áudio do trecho ficou quase vazio (": "L'audio de l'extrait est presque vide (",
    " KB) — tipicamente silêncio (falha comum em gravações Meet). ": " Ko) — généralement du silence (problème fréquent avec les enregistrements Meet). ",
    "Clica «Primeiros 15 min», espera a extração FFmpeg terminar, e tenta no Chrome/Edge.": "Cliquez sur « 15 premières min », attendez la fin de l'extraction FFmpeg et essayez dans Chrome/Edge.",
    "O áudio extraído no browser parece silêncio (sem energia útil). ": "L'audio extrait dans le navigateur semble être du silence. ",
    "Tenta «Só um trecho» (ex.: primeiros 15 min) ou outro browser (Chrome/Edge).": "Essayez « Un extrait seulement » (ex. : 15 premières min) ou un autre navigateur (Chrome/Edge).",
    "A extrair áudio do trecho com FFmpeg…": "Extraction de l'audio de l'extrait avec FFmpeg…",
    "FFmpeg falhou — a tentar corte rápido (WebAV)…": "FFmpeg a échoué — essai de la découpe rapide (WebAV)…",
    "A gravar só o áudio em tempo real (~": "Enregistrement de l'audio seul en temps réel (~",
    " min). Não feches a página…": " min). Ne fermez pas la page…",
    "Não foi possível extrair o áudio deste trecho": "Impossible d'extraire l'audio de cet extrait",
    ". Tenta um trecho ≤ 15 min ou comprime o vídeo antes.": ". Essayez un extrait ≤ 15 min ou compressez la vidéo avant.",
    "O trecho ainda fica com ~": "L'extrait fait encore ~",
    " MB (limite ": " Mo (limite ",
    " MB). Escolhe um trecho mais curto.": " Mo). Choisissez un extrait plus court.",
    "Corte WebAV falhou — a tentar FFmpeg…": "La découpe WebAV a échoué — essai avec FFmpeg…",
    "A extrair só o áudio do trecho no browser…": "Extraction de l'audio seul de l'extrait dans le navigateur…",
    "A cortar o trecho no browser…": "Découpe de l'extrait dans le navigateur…",
    "Não foi possível cortar este trecho no browser": "Impossible de découper cet extrait dans le navigateur",
    ". Tenta Chrome/Edge, um trecho mais curto (estimativa ~": ". Essayez Chrome/Edge, un extrait plus court (estimation ~",
    " MB), ou comprime o vídeo antes de enviar.": " Mo), ou compressez la vidéo avant l'envoi.",
    "A ler a duração do vídeo…": "Lecture de la durée de la vidéo…",
    "A extrair o áudio no browser (mais rápido que enviar o vídeo inteiro)…": "Extraction de l'audio dans le navigateur (plus rapide que d'envoyer toute la vidéo)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio.": "Impossible de lire la durée de la vidéo pour extraire l'audio.",
    "Extração de áudio falhou — a enviar o vídeo original (mais lento, mas fiável)…": "L'extraction audio a échoué — envoi de la vidéo d'origine (plus lent, mais fiable)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio completo.": "Impossible de lire la durée de la vidéo pour extraire l'audio complet.",
    "A extrair o áudio no browser (mais rápido que enviar ": "Extraction de l'audio dans le navigateur (plus rapide que d'envoyer ",
    " MB de vídeo)…": " Mo de vidéo)…",
    "A extrair o áudio do ficheiro completo no browser…": "Extraction de l'audio du fichier complet dans le navigateur…",
    "Não foi possível extrair o áudio completo. Tenta «Só um trecho» (ex.: primeiros 15 min).": "Impossible d'extraire l'audio complet. Essayez « Un extrait seulement » (ex. : 15 premières min).",
    "Trecho inválido — ajusta início e fim.": "Extrait invalide — ajustez le début et la fin.",
    "Não foi possível cortar no browser. Escolhe um trecho mais curto (ex.: primeiros 15 min) ou comprime o vídeo antes de enviar — não enviamos o ficheiro completo.": "Impossible de découper dans le navigateur. Choisissez un extrait plus court (ex. : 15 premières min) ou compressez la vidéo avant l'envoi — nous n'envoyons pas le fichier complet.",
    "Corte local falhou — a enviar ficheiro (": "La découpe locale a échoué — envoi du fichier (",
    " MB). O servidor usa só o trecho.": " Mo). Le serveur n'utilise que l'extrait."
   },
   "de": {
    "Escolher trecho a transcrever": "Abschnitt zum Transkribieren wählen",
    "Ficheiro longo — o que queres transcrever?": "Lange Datei — was möchtest du transkribieren?",
    "Modo de transcrição": "Transkriptionsmodus",
    "Ficheiro completo — todo o áudio": "Ganze Datei — das gesamte Audio",
    "Só um trecho — escolhe início e fim": "Nur ein Abschnitt — Anfang und Ende wählen",
    "Início do trecho": "Anfang des Abschnitts",
    "Fim do trecho": "Ende des Abschnitts",
    "Primeiros 15 min": "Erste 15 Min.",
    "Primeiros 30 min": "Erste 30 Min.",
    "Primeira hora": "Erste Stunde",
    "Em ficheiros muito grandes (500+ MB) o corte pode demorar 1–3 minutos — vês o progresso ao clicar em Transcrever.": "Bei sehr großen Dateien (500+ MB) kann das Schneiden 1–3 Minuten dauern — den Fortschritt siehst du nach Klick auf Transkribieren.",
    "▶ Ouvir / ver trecho": "▶ Abschnitt anhören / ansehen",
    "⏹ Parar": "⏹ Stopp",
    "Trecho: ": "Abschnitt: ",
    "Este ficheiro passa o limite de ": "Diese Datei überschreitet das Limit von ",
    " MB para upload de vídeo. Podes escolher «Ficheiro completo» — extraímos só o áudio no browser (rápido) — ou «Só um trecho».": " MB für Video-Uploads. Du kannst «Ganze Datei» wählen — wir extrahieren nur das Audio im Browser (schnell) — oder «Nur ein Abschnitt».",
    "Com um trecho escolhido, cortamos no teu dispositivo antes do envio.": "Mit einem gewählten Abschnitt schneiden wir ihn vor dem Hochladen auf deinem Gerät.",
    "Ficheiro completo: extraímos o áudio no browser e enviamos só o som (mais rápido).": "Ganze Datei: Wir extrahieren das Audio im Browser und laden nur den Ton hoch (schneller).",
    "a ler a duração…": "Dauer wird gelesen…",
    "duração indisponível": "Dauer nicht verfügbar",
    "Nenhum ficheiro selecionado.": "Keine Datei ausgewählt.",
    "Ajusta o trecho ou escolhe «Ficheiro completo» (extraímos o áudio no browser).": "Passe den Abschnitt an oder wähle «Ganze Datei» (wir extrahieren das Audio im Browser).",
    "Ajusta o início e fim do trecho.": "Passe Anfang und Ende des Abschnitts an.",
    "A carregar ferramenta de corte (pode demorar em ficheiros grandes)": "Schneidewerkzeug wird geladen (kann bei großen Dateien dauern)",
    "A descarregar motor FFmpeg…": "FFmpeg wird heruntergeladen…",
    "A cortar no browser… ": "Schneiden im Browser… ",
    "A preparar FFmpeg WASM…": "FFmpeg WASM wird vorbereitet…",
    "A carregar motor de corte rápido": "Schnelles Schneidewerkzeug wird geladen",
    "WebCodecs indisponível neste browser.": "WebCodecs ist in diesem Browser nicht verfügbar.",
    "A analisar vídeo Meet/ecrã (ficheiros grandes demoram)": "Meet-/Bildschirmvideo wird analysiert (große Dateien dauern länger)",
    "A abrir o vídeo para cortar": "Video wird zum Schneiden geöffnet",
    "A extrair áudio do trecho (rápido)… ": "Audio des Abschnitts wird extrahiert (schnell)… ",
    "A cortar vídeo do trecho (rápido)… ": "Video des Abschnitts wird geschnitten (schnell)… ",
    "Trecho vazio.": "Leerer Abschnitt.",
    "Áudio do trecho pronto (": "Audio des Abschnitts fertig (",
    "Vídeo do trecho pronto (": "Video des Abschnitts fertig (",
    "A montar o ficheiro para cortar (~": "Datei wird zum Schneiden geladen (~",
    "A cortar o trecho com FFmpeg (~": "Abschnitt wird mit FFmpeg geschnitten (~",
    " min de áudio)…": " Min. Audio)…",
    "Trecho FFmpeg vazio.": "Leerer FFmpeg-Abschnitt.",
    "Trecho pronto (": "Abschnitt fertig (",
    "Pré-visualização do vídeo indisponível.": "Videovorschau nicht verfügbar.",
    "O browser não consegue gravar áudio deste vídeo.": "Der Browser kann das Audio dieses Videos nicht aufnehmen.",
    "Web Audio API indisponível neste browser.": "Web Audio API ist in diesem Browser nicht verfügbar.",
    "A gravar áudio do trecho (~": "Audio des Abschnitts wird aufgenommen (~",
    " min em tempo real — método lento)…": " Min. in Echtzeit — langsame Methode)…",
    "Falha ao gravar áudio.": "Audioaufnahme fehlgeschlagen.",
    "A gravar áudio do trecho… ": "Audio des Abschnitts wird aufgenommen… ",
    "A fechar extração do trecho…": "Extraktion des Abschnitts wird abgeschlossen…",
    "Não foi possível posicionar o vídeo no início do trecho (gravações Meet por vezes não permitem salto preciso).": "Das Video konnte nicht an den Anfang des Abschnitts springen (Meet-Aufnahmen erlauben manchmal kein genaues Springen).",
    "O início do trecho está demasiado perto do fim do vídeo.": "Der Anfang des Abschnitts liegt zu nah am Ende des Videos.",
    "Falha ao carregar o vídeo para gravar o áudio.": "Video konnte zum Aufnehmen des Audios nicht geladen werden.",
    "Falha ao gravar áudio do trecho.": "Audio des Abschnitts konnte nicht aufgenommen werden.",
    "O áudio do trecho ficou quase vazio (": "Das Audio des Abschnitts ist fast leer (",
    " KB) — tipicamente silêncio (falha comum em gravações Meet). ": " KB) — meist Stille (häufiger Fehler bei Meet-Aufnahmen). ",
    "Clica «Primeiros 15 min», espera a extração FFmpeg terminar, e tenta no Chrome/Edge.": "Klicke auf «Erste 15 Min.», warte, bis die FFmpeg-Extraktion fertig ist, und versuche es in Chrome/Edge.",
    "O áudio extraído no browser parece silêncio (sem energia útil). ": "Das im Browser extrahierte Audio scheint Stille zu sein. ",
    "Tenta «Só um trecho» (ex.: primeiros 15 min) ou outro browser (Chrome/Edge).": "Versuche «Nur ein Abschnitt» (z. B. erste 15 Min.) oder einen anderen Browser (Chrome/Edge).",
    "A extrair áudio do trecho com FFmpeg…": "Audio des Abschnitts wird mit FFmpeg extrahiert…",
    "FFmpeg falhou — a tentar corte rápido (WebAV)…": "FFmpeg fehlgeschlagen — schnelles Schneiden (WebAV) wird versucht…",
    "A gravar só o áudio em tempo real (~": "Nur das Audio wird in Echtzeit aufgenommen (~",
    " min). Não feches a página…": " Min.). Schließe die Seite nicht…",
    "Não foi possível extrair o áudio deste trecho": "Das Audio dieses Abschnitts konnte nicht extrahiert werden",
    ". Tenta um trecho ≤ 15 min ou comprime o vídeo antes.": ". Versuche einen Abschnitt ≤ 15 Min. oder komprimiere das Video vorher.",
    "O trecho ainda fica com ~": "Der Abschnitt hat noch ~",
    " MB (limite ": " MB (Limit ",
    " MB). Escolhe um trecho mais curto.": " MB). Wähle einen kürzeren Abschnitt.",
    "Corte WebAV falhou — a tentar FFmpeg…": "WebAV-Schnitt fehlgeschlagen — FFmpeg wird versucht…",
    "A extrair só o áudio do trecho no browser…": "Nur das Audio des Abschnitts wird im Browser extrahiert…",
    "A cortar o trecho no browser…": "Abschnitt wird im Browser geschnitten…",
    "Não foi possível cortar este trecho no browser": "Dieser Abschnitt konnte im Browser nicht geschnitten werden",
    ". Tenta Chrome/Edge, um trecho mais curto (estimativa ~": ". Versuche Chrome/Edge, einen kürzeren Abschnitt (geschätzt ~",
    " MB), ou comprime o vídeo antes de enviar.": " MB) oder komprimiere das Video vor dem Hochladen.",
    "A ler a duração do vídeo…": "Videodauer wird gelesen…",
    "A extrair o áudio no browser (mais rápido que enviar o vídeo inteiro)…": "Audio wird im Browser extrahiert (schneller als das ganze Video hochzuladen)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio.": "Die Videodauer konnte zum Extrahieren des Audios nicht gelesen werden.",
    "Extração de áudio falhou — a enviar o vídeo original (mais lento, mas fiável)…": "Audioextraktion fehlgeschlagen — Originalvideo wird hochgeladen (langsamer, aber zuverlässig)…",
    "Não foi possível ler a duração do vídeo para extrair o áudio completo.": "Die Videodauer konnte zum Extrahieren des gesamten Audios nicht gelesen werden.",
    "A extrair o áudio no browser (mais rápido que enviar ": "Audio wird im Browser extrahiert (schneller als ",
    " MB de vídeo)…": " MB Video hochzuladen)…",
    "A extrair o áudio do ficheiro completo no browser…": "Audio der ganzen Datei wird im Browser extrahiert…",
    "Não foi possível extrair o áudio completo. Tenta «Só um trecho» (ex.: primeiros 15 min).": "Das gesamte Audio konnte nicht extrahiert werden. Versuche «Nur ein Abschnitt» (z. B. erste 15 Min.).",
    "Trecho inválido — ajusta início e fim.": "Ungültiger Abschnitt — Anfang und Ende anpassen.",
    "Não foi possível cortar no browser. Escolhe um trecho mais curto (ex.: primeiros 15 min) ou comprime o vídeo antes de enviar — não enviamos o ficheiro completo.": "Schneiden im Browser nicht möglich. Wähle einen kürzeren Abschnitt (z. B. erste 15 Min.) oder komprimiere das Video vor dem Hochladen — wir laden nicht die ganze Datei hoch.",
    "Corte local falhou — a enviar ficheiro (": "Lokaler Schnitt fehlgeschlagen — Datei wird hochgeladen (",
    " MB). O servidor usa só o trecho.": " MB). Der Server verwendet nur den Abschnitt."
   }
  };
  var LANG = (document.documentElement.lang || "pt").slice(0, 2).toLowerCase();
  function L(pt) {
    return (TR[LANG] && TR[LANG][pt]) || pt;
  }

  var DURATION_THRESHOLD_SEC = 300;
  var SIZE_THRESHOLD_MB = 50;
  /** Cortar localmente se o ficheiro for grande e o trecho for claramente mais curto. */
  var CLIENT_TRIM_MIN_MB = 50;
  var CLIENT_TRIM_MAX_SEGMENT_RATIO = 0.85;
  var CLIENT_TRIM_LARGE_MB = 120;
  /** Em «Ficheiro completo» + transcrição: extrair áudio se o vídeo for ≥ isto (upload mais rápido). */
  var FULL_FILE_AUDIO_EXTRACT_MIN_MB = 20;
  /** Acima disto o FFmpeg.wasm tende a falhar — usar WebAV (corte rápido). */
  var WASM_TRIM_MAX_BYTES = 150 * 1024 * 1024;
  /** MediaRecorder grava em tempo real — último recurso se WebAV/FFmpeg falharem. */
  var MEDIA_RECORDER_MAX_SEC = 15 * 60;
  /** Áudio com fala típica >> silêncio Opus (~0.5–1.5 KB/s). */
  var MIN_AUDIO_BYTES_PER_SEC = 2500;
  var MIN_AUDIO_BYTES_FLOOR = 20000;

  var state = {
    file: null,
    objectUrl: null,
    isVideo: false,
    duration: 0,
    startSec: 0,
    endSec: 0,
    mode: "full",
    visible: false,
    maxFileMb: 500,
    rangeTouched: false,
    durationPending: false,
    durationPromise: null,
  };

  function $(id) {
    return document.getElementById(id);
  }

  function formatTime(sec) {
    sec = Math.max(0, Math.round(sec));
    var h = Math.floor(sec / 3600);
    var m = Math.floor((sec % 3600) / 60);
    var s = sec % 60;
    if (h > 0) {
      return h + ":" + String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
    }
    return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  }

  function formatDuration(sec) {
    sec = Math.max(0, Math.round(sec));
    if (sec < 60) return sec + " s";
    var m = Math.round(sec / 60);
    if (m < 60) return m + " min";
    var h = Math.floor(m / 60);
    var rm = m % 60;
    return h + " h" + (rm ? " " + rm + " min" : "");
  }

  function fileSizeMb(file) {
    return file.size / (1024 * 1024);
  }

  function shouldOfferTrim(durationSec, sizeMb) {
    return durationSec > DURATION_THRESHOLD_SEC || sizeMb > SIZE_THRESHOLD_MB;
  }

  function isOverUploadLimit(file) {
    return file && fileSizeMb(file) > state.maxFileMb;
  }

  function ensurePanel() {
    var panel = $("oeTrimPanel");
    if (panel) {
      // Remount se o markup antigo (só radios / spans partidos) ainda estiver no DOM
      var mode = panel.querySelector(".oe-trim-mode");
      var needsRemount =
        !mode ||
        (mode.textContent || "").indexOf(L("Ficheiro completo — todo o áudio")) < 0 ||
        (mode.textContent || "").indexOf(L("Só um trecho — escolhe início e fim")) < 0 ||
        !panel.querySelector("#oeTrimForceNote");
      if (needsRemount) {
        restorePreviewAfterDrop(panel);
        panel.parentNode && panel.parentNode.removeChild(panel);
        panel = null;
      } else {
        // Vídeo sempre após a drop zone (topo); painel por baixo
        restorePreviewAfterDrop(panel);
        placePanelAfterPreview(panel);
        return panel;
      }
    }
    panel = document.createElement("section");
    panel.id = "oeTrimPanel";
    panel.className = "oe-trim-panel hidden";
    panel.setAttribute("aria-label", L("Escolher trecho a transcrever"));
    panel.innerHTML =
      '<div class="oe-trim-panel__head">' +
      '<h2 class="oe-trim-panel__title">' + L("Ficheiro longo — o que queres transcrever?") + '</h2>' +
      '<p class="oe-trim-panel__meta" id="oeTrimMeta"></p>' +
      "</div>" +
      '<div class="oe-trim-mode" role="radiogroup" aria-label="' + L("Modo de transcrição") + '">' +
      '<label class="oe-trim-mode__opt" for="oeTrimModeFull">' +
      '<input id="oeTrimModeFull" type="radio" name="oeTrimMode" value="full" checked>' +
      " " + L("Ficheiro completo — todo o áudio") + "</label>" +
      '<label class="oe-trim-mode__opt" for="oeTrimModeSegment">' +
      '<input id="oeTrimModeSegment" type="radio" name="oeTrimMode" value="segment">' +
      " " + L("Só um trecho — escolhe início e fim") + "</label>" +
      "</div>" +
      '<p class="oe-trim-panel__note" id="oeTrimForceNote"></p>' +
      '<div class="oe-trim-segment hidden" id="oeTrimSegment">' +
      '<div class="oe-trim-preview-wrap">' +
      '<video id="oeTrimVideo" class="oe-trim-preview hidden" controls playsinline preload="metadata"></video>' +
      '<audio id="oeTrimAudio" class="oe-trim-preview hidden" controls preload="metadata"></audio>' +
      "</div>" +
      '<div class="oe-trim-timeline">' +
      '<div class="oe-trim-timeline__labels"><span id="oeTrimStartLabel">00:00</span><span id="oeTrimEndLabel">00:00</span></div>' +
      '<div class="oe-trim-timeline__track">' +
      '<div class="oe-trim-timeline__fill" id="oeTrimFill"></div>' +
      '<input type="range" id="oeTrimStart" class="oe-trim-timeline__range oe-trim-timeline__range--start" min="0" max="1000" value="0" step="1" aria-label="' + L("Início do trecho") + '">' +
      '<input type="range" id="oeTrimEnd" class="oe-trim-timeline__range oe-trim-timeline__range--end" min="0" max="1000" value="1000" step="1" aria-label="' + L("Fim do trecho") + '">' +
      "</div>" +
      "</div>" +
      '<div class="oe-trim-presets">' +
      '<button type="button" class="oe-trim-preset" data-sec="900">' + L("Primeiros 15 min") + '</button>' +
      '<button type="button" class="oe-trim-preset" data-sec="1800">' + L("Primeiros 30 min") + '</button>' +
      '<button type="button" class="oe-trim-preset" data-sec="3600">' + L("Primeira hora") + '</button>' +
      "</div>" +
      '<p class="oe-trim-summary" id="oeTrimSummary"></p>' +
      '<p class="oe-trim-panel__note">' + L("Em ficheiros muito grandes (500+ MB) o corte pode demorar 1–3 minutos — vês o progresso ao clicar em Transcrever.") + '</p>' +
      '<button type="button" class="oe-trim-play" id="oeTrimPlay">' + L("▶ Ouvir / ver trecho") + '</button>' +
      "</div>";
    // Ordem: drop zone → vídeo (topo) → painel de opções (por baixo)
    restorePreviewAfterDrop(null);
    placePanelAfterPreview(panel);
    bindPanelEvents(panel);
    return panel;
  }

  function restorePreviewAfterDrop(panel) {
    var preview = $("videoPreviewWrap");
    var drop = $("dropZone");
    if (!preview || !drop || !drop.parentNode) return;
    if (panel && panel.contains(preview)) {
      drop.parentNode.insertBefore(preview, drop.nextSibling);
      return;
    }
    if (preview.previousElementSibling !== drop) {
      drop.parentNode.insertBefore(preview, drop.nextSibling);
    }
  }

  function placePanelAfterPreview(panel) {
    if (!panel) return;
    var preview = $("videoPreviewWrap");
    var drop = $("dropZone");
    var anchor = preview || drop;
    if (anchor && anchor.parentNode) {
      if (panel.parentNode !== anchor.parentNode || panel.previousElementSibling !== anchor) {
        anchor.parentNode.insertBefore(panel, anchor.nextSibling);
      }
    } else {
      var form = $("uploadForm");
      if (form && !panel.parentNode) form.appendChild(panel);
    }
  }

  function getMediaEl() {
    // Vídeo: preview fixo do upload (não saltar de posição ao mudar de modo)
    if (state.isVideo) {
      return $("uploadVideoPreview") || $("oeTrimVideo");
    }
    return $("oeTrimAudio");
  }

  function updateFill() {
    var fill = $("oeTrimFill");
    if (!fill || !state.duration) return;
    var left = (state.startSec / state.duration) * 100;
    var width = ((state.endSec - state.startSec) / state.duration) * 100;
    fill.style.left = left + "%";
    fill.style.width = Math.max(0, width) + "%";
  }

  function updateSummary() {
    var summary = $("oeTrimSummary");
    var startLabel = $("oeTrimStartLabel");
    var endLabel = $("oeTrimEndLabel");
    if (startLabel) startLabel.textContent = formatTime(state.startSec);
    if (endLabel) endLabel.textContent = formatTime(state.endSec);
    if (summary) {
      var len = Math.max(0, state.endSec - state.startSec);
      summary.textContent =
        L("Trecho: ") +
        formatTime(state.startSec) +
        " → " +
        formatTime(state.endSec) +
        " (" +
        formatDuration(len) +
        ")";
    }
    updateFill();
    syncRangeInputs();
    global.dispatchEvent(new CustomEvent("oe-trim-change", { detail: getSelection() }));
  }

  function syncRangeInputs() {
    if (!(state.duration > 0)) return;
    var max = Math.max(1, Math.round(state.duration * 10));
    var start = $("oeTrimStart");
    var end = $("oeTrimEnd");
    if (!start || !end) return;
    start.max = String(max);
    end.max = String(max);
    start.value = String(Math.round(state.startSec * 10));
    end.value = String(Math.round(state.endSec * 10));
  }

  function readRanges() {
    var start = $("oeTrimStart");
    var end = $("oeTrimEnd");
    if (!start || !end || !state.duration) return;
    state.rangeTouched = true;
    stopSegmentPreview();
    state.startSec = Math.min(parseInt(start.value, 10) / 10, state.duration);
    state.endSec = Math.min(parseInt(end.value, 10) / 10, state.duration);
    if (state.endSec <= state.startSec + 1) {
      state.endSec = Math.min(state.duration, state.startSec + 60);
      end.value = String(Math.round(state.endSec * 10));
    }
    updateSummary();
  }

  function syncUploadPreviewVisibility() {
    var uploadPreviewWrap = $("videoPreviewWrap");
    if (!uploadPreviewWrap) return;
    if (!(state.visible && state.isVideo && state.objectUrl)) return;
    var uploadPreview = $("uploadVideoPreview");
    if (uploadPreview && !uploadPreview.getAttribute("src")) {
      uploadPreview.src = state.objectUrl;
      uploadPreview.load();
    }
    // Sempre visível — o vídeo mantém a posição em ambos os modos
    uploadPreviewWrap.classList.remove("hidden");
  }

  function setMode(mode) {
    stopSegmentPreview();
    state.mode = mode;
    var segment = $("oeTrimSegment");
    var radios = document.querySelectorAll('input[name="oeTrimMode"]');
    radios.forEach(function (r) {
      r.checked = r.value === mode;
    });
    if (segment) segment.classList.toggle("hidden", mode !== "segment");
    syncUploadPreviewVisibility();
    updateForceNote();
    global.dispatchEvent(new CustomEvent("oe-trim-change", { detail: getSelection() }));
  }

  function updateForceNote() {
    var note = $("oeTrimForceNote");
    if (!note || !state.file) return;
    var fullRadio = document.querySelector('input[name="oeTrimMode"][value="full"]');
    if (fullRadio) fullRadio.disabled = false;
    // Sempre visível para o layout não saltar ao mudar de modo
    note.classList.remove("hidden");
    if (isOverUploadLimit(state.file)) {
      note.textContent =
        L("Este ficheiro passa o limite de ") +
        state.maxFileMb +
        L(" MB para upload de vídeo. Podes escolher «Ficheiro completo» — extraímos só o áudio no browser (rápido) — ou «Só um trecho».");
    } else if (state.mode === "segment") {
      note.textContent =
        L("Com um trecho escolhido, cortamos no teu dispositivo antes do envio.");
    } else {
      note.textContent =
        L("Ficheiro completo: extraímos o áudio no browser e enviamos só o som (mais rápido).");
    }
  }

  function applyPreset(seconds) {
    if (!state.duration) return;
    state.rangeTouched = true;
    stopSegmentPreview();
    state.startSec = 0;
    state.endSec = Math.min(state.duration, seconds);
    updateSummary();
  }

  function bindPanelEvents(panel) {
    panel.querySelectorAll('input[name="oeTrimMode"]').forEach(function (radio) {
      radio.addEventListener("change", function () {
        if (radio.checked) setMode(radio.value);
      });
    });
    var start = $("oeTrimStart");
    var end = $("oeTrimEnd");
    if (start) start.addEventListener("input", readRanges);
    if (end) end.addEventListener("input", readRanges);
    panel.querySelectorAll(".oe-trim-preset").forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyPreset(parseInt(btn.getAttribute("data-sec"), 10) || 900);
      });
    });
    var playBtn = $("oeTrimPlay");
    if (playBtn) {
      playBtn.addEventListener("click", function () {
        if (isSegmentPreviewPlaying()) {
          stopSegmentPreview();
        } else {
          playSegmentPreview();
        }
      });
    }
  }

  function renderMeta() {
    var meta = $("oeTrimMeta");
    if (!meta || !state.file) return;
    var durLabel;
    if (state.duration > 0) durLabel = formatDuration(state.duration);
    else if (state.durationPending) durLabel = L("a ler a duração…");
    else durLabel = L("duração indisponível");
    meta.textContent =
      state.file.name +
      " · " +
      durLabel +
      " · " +
      Math.round(fileSizeMb(state.file)) +
      " MB";
  }

  function applyKnownDuration(durationSec) {
    if (!state.visible || !(durationSec > 0)) return;
    var untouched = !state.rangeTouched;
    var prevDuration = state.duration;
    state.duration = durationSec;
    state.durationPending = false;
    if (untouched) {
      state.startSec = 0;
      state.endSec =
        state.mode === "segment" && isOverUploadLimit(state.file)
          ? Math.min(durationSec, 900)
          : durationSec;
    } else {
      if (prevDuration > 0 && state.endSec >= prevDuration - 0.5) state.endSec = durationSec;
      state.endSec = Math.min(Math.max(state.endSec, state.startSec + 1), durationSec);
      state.startSec = Math.min(state.startSec, Math.max(0, state.endSec - 1));
    }
    renderMeta();
    updateSummary();
    updateForceNote();
  }

  function showPanel(file, durationSec, objectUrl, isVideo) {
    var panel = ensurePanel();
    state.file = file;
    state.objectUrl = objectUrl;
    state.isVideo = isVideo;
    state.duration = durationSec || 0;
    state.startSec = 0;
    state.endSec = state.duration || 0;
    state.visible = true;
    state.rangeTouched = false;
    state.durationPending = !(state.duration > 0);
    renderMeta();

    var video = $("oeTrimVideo");
    var audio = $("oeTrimAudio");
    var previewWrap = panel.querySelector(".oe-trim-preview-wrap");
    if (video && audio) {
      // Em vídeo usamos o player fixo (#uploadVideoPreview); escondemos o duplicado
      video.classList.add("hidden");
      audio.classList.toggle("hidden", isVideo);
      if (previewWrap) previewWrap.classList.toggle("hidden", !!isVideo);
      if (!isVideo) {
        audio.src = objectUrl || "";
        audio.load();
      }
      bindPreviewMediaEvents();
    }

    panel.classList.remove("hidden");
    if (typeof panel.scrollIntoView === "function") {
      panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    // Acima do limite: default a trecho (mais rápido), mas «completo» fica disponível
    if (isOverUploadLimit(file)) {
      setMode("segment");
      state.startSec = 0;
      state.endSec = state.duration > 0 ? Math.min(state.duration, 900) : 900;
      // Aquecer motores enquanto o utilizador escolhe o trecho
      preloadTrimEngines();
    } else {
      setMode("full");
      if (fileSizeMb(file) >= CLIENT_TRIM_MIN_MB) preloadTrimEngines();
    }
    updateSummary();
    updateForceNote();
    syncUploadPreviewVisibility();
  }

  function hidePanel() {
    stopSegmentPreview();
    var panel = $("oeTrimPanel");
    if (panel) panel.classList.add("hidden");
    state.file = null;
    state.visible = false;
    state.durationPending = false;
    state.durationPromise = null;
    state.rangeTouched = false;
    var video = $("oeTrimVideo");
    var audio = $("oeTrimAudio");
    if (video) {
      video.pause();
      video.removeAttribute("src");
      video.load();
    }
    if (audio) {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
    }
  }

  function getSelection() {
    var over = state.file ? isOverUploadLimit(state.file) : false;
    return {
      mode: state.mode,
      startSec: state.startSec,
      endSec: state.endSec,
      duration: state.duration,
      requiresClientAudio: over,
      requiresSegment: false,
      isValid:
        state.mode === "full" ||
        (state.endSec > state.startSec + 1 && state.duration > 0),
    };
  }

  function appendToFormData(formData) {
    var sel = getSelection();
    if (sel.mode === "segment" && sel.isValid) {
      formData.append("trim_start_sec", String(sel.startSec));
      formData.append("trim_end_sec", String(sel.endSec));
    }
  }

  function canUploadFile(file) {
    if (!file) return false;
    if (!state.visible || !isSameFile(state.file, file)) return !isOverUploadLimit(file);
    if (state.durationPending && !(state.duration > 0)) return true;
    var sel = getSelection();
    // Acima do limite: ok em modo completo (extraímos áudio) ou trecho válido
    if (isOverUploadLimit(file)) {
      if (sel.mode === "full") return state.duration > 0;
      return sel.isValid;
    }
    if (sel.mode === "segment" && !sel.isValid) return false;
    return true;
  }

  function uploadBlockReason(file) {
    if (!file) return L("Nenhum ficheiro selecionado.");
    if (!canUploadFile(file)) {
      if (isOverUploadLimit(file)) {
        return L("Ajusta o trecho ou escolhe «Ficheiro completo» (extraímos o áudio no browser).");
      }
      return L("Ajusta o início e fim do trecho.");
    }
    return "";
  }

  var ffmpegCache = null;
  var ffmpegLoadPromise = null;
  var previewTimeListener = null;

  var PREVIEW_LABEL_PLAY = L("▶ Ouvir / ver trecho");
  var PREVIEW_LABEL_STOP = L("⏹ Parar");

  function stopSegmentPreview() {
    var media = getMediaEl();
    var playBtn = $("oeTrimPlay");
    if (media) {
      media.pause();
      if (previewTimeListener) {
        media.removeEventListener("timeupdate", previewTimeListener);
        previewTimeListener = null;
      }
    }
    if (playBtn) {
      playBtn.textContent = PREVIEW_LABEL_PLAY;
      playBtn.setAttribute("aria-pressed", "false");
    }
  }

  function isSegmentPreviewPlaying() {
    var media = getMediaEl();
    return !!(media && !media.paused && !media.ended);
  }

  function playSegmentPreview() {
    var media = getMediaEl();
    var playBtn = $("oeTrimPlay");
    if (!media) return;
    stopSegmentPreview();
    media.currentTime = state.startSec;
    var playPromise = media.play();
    if (playBtn) {
      playBtn.textContent = PREVIEW_LABEL_STOP;
      playBtn.setAttribute("aria-pressed", "true");
    }
    previewTimeListener = function () {
      if (media.currentTime >= state.endSec - 0.05) {
        stopSegmentPreview();
      }
    };
    media.addEventListener("timeupdate", previewTimeListener);
    if (playPromise && playPromise.catch) {
      playPromise.catch(function () {
        stopSegmentPreview();
      });
    }
  }

  function bindPreviewMediaEvents() {
    ["oeTrimVideo", "oeTrimAudio"].forEach(function (id) {
      var media = $(id);
      if (!media || media.dataset.oeTrimBound) return;
      media.dataset.oeTrimBound = "1";
      media.addEventListener("pause", function () {
        if ($("oeTrimPlay") && $("oeTrimPlay").getAttribute("aria-pressed") === "true") {
          stopSegmentPreview();
        }
      });
      media.addEventListener("ended", stopSegmentPreview);
    });
  }

  function startProgressHeartbeat(onProgress, baseMsg) {
    onProgress = onProgress || function () {};
    var started = Date.now();
    var tick = 0;
    onProgress(baseMsg);
    var id = setInterval(function () {
      tick += 1;
      var sec = Math.floor((Date.now() - started) / 1000);
      var mm = Math.floor(sec / 60);
      var ss = String(sec % 60).padStart(2, "0");
      var dots = "…";
      if (tick % 3 === 1) dots = ".";
      else if (tick % 3 === 2) dots = "..";
      onProgress(baseMsg + " (" + mm + ":" + ss + ")" + dots);
    }, 1000);
    return function stop() {
      clearInterval(id);
    };
  }

  async function loadFfmpeg(onProgress) {
    if (ffmpegCache) return ffmpegCache;
    if (ffmpegLoadPromise) return ffmpegLoadPromise;

    ffmpegLoadPromise = (async function () {
      onProgress = onProgress || function () {};
      var stopHb = startProgressHeartbeat(
        onProgress,
        L("A carregar ferramenta de corte (pode demorar em ficheiros grandes)")
      );
      try {
        // Pacote FFmpeg na mesma origem — Workers cross-origin (jsDelivr) são bloqueados pelo browser
        var ffmpegMod = await import("/js/ffmpeg/index.js");
        onProgress(L("A descarregar motor FFmpeg…"));
        var utilMod = await import(
          "https://cdn.jsdelivr.net/npm/@ffmpeg/util@0.12.1/dist/esm/index.js"
        );
        var FFmpeg = ffmpegMod.FFmpeg;
        var fetchFile = utilMod.fetchFile;
        var toBlobURL = utilMod.toBlobURL;
        var ffmpeg = new FFmpeg();
        ffmpeg.on("progress", function (ev) {
          var pct = ev && ev.progress != null ? Math.round(ev.progress * 100) : 0;
          onProgress(L("A cortar no browser… ") + pct + "%");
        });
        var coreBase = "https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.6/dist/esm";
        onProgress(L("A preparar FFmpeg WASM…"));
        await ffmpeg.load({
          coreURL: await toBlobURL(coreBase + "/ffmpeg-core.js", "text/javascript"),
          wasmURL: await toBlobURL(coreBase + "/ffmpeg-core.wasm", "application/wasm"),
        });
        ffmpegCache = ffmpeg;
        ffmpeg._fetchFile = fetchFile;
        return ffmpeg;
      } finally {
        stopHb();
      }
    })();

    try {
      return await ffmpegLoadPromise;
    } catch (err) {
      ffmpegLoadPromise = null;
      throw err;
    }
  }

  function preloadTrimEngines() {
    // Aquecer FFmpeg/WebAV em background quando o painel de trecho aparece
    loadFfmpeg(function () {}).catch(function () {});
    loadAvCliper().catch(function () {});
  }

  function segmentDurationSec(sel) {
    if (!sel || sel.mode !== "segment") return 0;
    return Math.max(0, sel.endSec - sel.startSec);
  }

  function shouldTrimClientSide(file, sel) {
    if (!file || !sel || !sel.isValid) return false;
    if (isOverUploadLimit(file)) return true;
    if (sel.mode !== "segment") return false;
    var sizeMb = fileSizeMb(file);
    var segmentSec = segmentDurationSec(sel);
    var totalSec = state.duration || segmentSec || 1;
    var ratio = segmentSec > 0 ? segmentSec / totalSec : 1;
    if (sizeMb >= CLIENT_TRIM_MIN_MB && ratio < CLIENT_TRIM_MAX_SEGMENT_RATIO) return true;
    if (sizeMb >= CLIENT_TRIM_LARGE_MB && ratio < 0.95) return true;
    return false;
  }

  function isSameFile(a, b) {
    return !!a && !!b && a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;
  }

  function pickRecorderMime() {
    var types = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
    for (var i = 0; i < types.length; i++) {
      if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(types[i])) {
        return types[i];
      }
    }
    return "";
  }

  function mimeToAudioExt(mime) {
    if (!mime) return "webm";
    if (mime.indexOf("ogg") >= 0) return "ogg";
    if (mime.indexOf("mp4") >= 0 || mime.indexOf("m4a") >= 0) return "m4a";
    return "webm";
  }

  function isMp4LikeFile(file) {
    if (!file) return false;
    var ext = (file.name.split(".").pop() || "").toLowerCase();
    if (ext === "mp4" || ext === "m4v" || ext === "mov") return true;
    var type = (file.type || "").toLowerCase();
    return type.indexOf("mp4") >= 0 || type.indexOf("quicktime") >= 0;
  }

  var avCliperLoadPromise = null;

  function loadAvCliper() {
    if (avCliperLoadPromise) return avCliperLoadPromise;
    avCliperLoadPromise = import("https://esm.sh/@webav/av-cliper@1.2.8").catch(function (err) {
      avCliperLoadPromise = null;
      throw err;
    });
    return avCliperLoadPromise;
  }

  async function readReadableStreamToBlob(stream, mime) {
    var reader = stream.getReader();
    var parts = [];
    while (true) {
      var chunk = await reader.read();
      if (chunk.done) break;
      if (chunk.value) parts.push(chunk.value);
    }
    return new Blob(parts, { type: mime || "application/octet-stream" });
  }

  function destroyClipSafe(clip) {
    if (clip && typeof clip.destroy === "function") {
      try {
        clip.destroy();
      } catch (_) {}
    }
  }

  function pickAudioExportClip(tracks, fallback) {
    if (!tracks || !tracks.length) return fallback;
    for (var i = 0; i < tracks.length; i++) {
      var meta = tracks[i].meta || {};
      if (meta.audioChanCount > 0 && (!meta.width || meta.width <= 2)) return tracks[i];
    }
    for (var j = 0; j < tracks.length; j++) {
      if ((tracks[j].meta || {}).audioChanCount > 0) return tracks[j];
    }
    return fallback;
  }

  /**
   * Corte rápido de MP4/MOV via WebCodecs (sem gravar em tempo real).
   * Gravações Google Meet / ecrã partilhado costumam ser fMP4 — precisa de fixFMP4Duration.
   */
  async function extractSegmentViaWebAV(file, startSec, endSec, onProgress, opts) {
    onProgress = onProgress || function () {};
    opts = opts || {};
    var audioOnly = !!opts.audioOnly;
    var stopLoadHb = startProgressHeartbeat(onProgress, L("A carregar motor de corte rápido"));
    var mod;
    try {
      mod = await loadAvCliper();
    } finally {
      stopLoadHb();
    }
    var MP4Clip = mod.MP4Clip;
    var Combinator = mod.Combinator;
    var OffscreenSprite = mod.OffscreenSprite;
    var fixFMP4Duration = mod.fixFMP4Duration;
    if (Combinator && Combinator.isSupported) {
      var supported = await Combinator.isSupported();
      if (!supported) throw new Error(L("WebCodecs indisponível neste browser."));
    }

    var durationUs = Math.round(Math.max(0.5, endSec - startSec) * 1e6);
    var startUs = Math.round(startSec * 1e6);

    async function openSourceClip() {
      var stream = file.stream();
      // Meet/Zoom e gravações de ecrã: duração em falta no contentor
      if (typeof fixFMP4Duration === "function") {
        var stopFixHb = startProgressHeartbeat(
          onProgress,
          L("A analisar vídeo Meet/ecrã (ficheiros grandes demoram)")
        );
        try {
          stream = await fixFMP4Duration(stream);
        } catch (fixErr) {
          console.warn("OuviescreviMediaTrim: fixFMP4Duration falhou", fixErr);
          stream = file.stream();
        } finally {
          stopFixHb();
        }
      }
      var clipOpts = audioOnly ? { audio: true } : undefined;
      var stopReadyHb = startProgressHeartbeat(onProgress, L("A abrir o vídeo para cortar"));
      try {
        var clip = new MP4Clip(stream, clipOpts);
        await clip.ready;
        return clip;
      } finally {
        stopReadyHb();
      }
    }

    var sourceClip = await openSourceClip();
    var splitHead = await sourceClip.split(startUs);
    var afterStart = splitHead[1];
    destroyClipSafe(sourceClip);
    var splitSegment = await afterStart.split(durationUs);
    var segment = splitSegment[0];
    destroyClipSafe(afterStart);
    destroyClipSafe(splitSegment[1]);
    await segment.ready;

    var exportClip = segment;
    if (audioOnly) {
      try {
        var splitTracks = await segment.splitTrack();
        exportClip = pickAudioExportClip(splitTracks, segment);
        if (splitTracks) {
          splitTracks.forEach(function (track) {
            if (track !== exportClip) destroyClipSafe(track);
          });
        }
        await exportClip.ready;
      } catch (_) {}
    }

    var progressLabel = audioOnly
      ? L("A extrair áudio do trecho (rápido)… ")
      : L("A cortar vídeo do trecho (rápido)… ");
    onProgress(progressLabel + "0%");
    var sprite = new OffscreenSprite(exportClip);
    var meta = exportClip.meta || {};
    var clipDuration = Math.max(durationUs, Math.round(meta.duration || 0) || durationUs);
    sprite.time = { offset: 0, duration: clipDuration };
    var com = new Combinator({
      width: Math.max(2, meta.width || 2),
      height: Math.max(2, meta.height || 2),
      bitrate: audioOnly ? 128000 : 1500000,
    });
    var stopProgress = null;
    if (com.on) {
      stopProgress = com.on("OutputProgress", function (progress) {
        onProgress(progressLabel + Math.round(progress * 100) + "%");
      });
    }
    try {
      await com.addSprite(sprite, { main: true });
      var outMime = "video/mp4";
      var outBlob = await readReadableStreamToBlob(com.output({ maxTime: clipDuration }), outMime);
      if (!outBlob.size) throw new Error(L("Trecho vazio."));
      if (audioOnly) await assertUsefulAudioBlob(outBlob, Math.max(0.5, endSec - startSec));
      onProgress(
        (audioOnly ? L("Áudio do trecho pronto (") : L("Vídeo do trecho pronto (")) +
          formatBlobMbLabel(outBlob.size) +
          ")."
      );
      var base = (file.name || "media").replace(/\.[^.]+$/, "");
      var ext = audioOnly ? "m4a" : (file.name.split(".").pop() || "mp4").toLowerCase();
      // Combinator exporta sempre MP4; para transcrever serve na mesma
      return new File([outBlob], base + "_trecho." + (audioOnly ? "mp4" : ext), {
        type: outBlob.type || outMime,
      });
    } finally {
      if (stopProgress) stopProgress();
      com.destroy();
      destroyClipSafe(sprite);
      destroyClipSafe(exportClip);
      if (exportClip !== segment) destroyClipSafe(segment);
    }
  }

  async function extractAudioSegmentViaWebAV(file, startSec, endSec, onProgress) {
    return extractSegmentViaWebAV(file, startSec, endSec, onProgress, { audioOnly: true });
  }

  /** FFmpeg + WORKERFS: lê o ficheiro grande sem o carregar todo para a RAM WASM. */
  async function extractSegmentViaFfmpegMount(file, startSec, endSec, onProgress, opts) {
    onProgress = onProgress || function () {};
    opts = opts || {};
    var ffmpeg = await loadFfmpeg(onProgress);
    var mountDir = "/oe_work";
    var ext = (file.name.split(".").pop() || "mp4").toLowerCase();
    var safeName = "input." + ext;
    var outName = opts.audioOnly ? "trecho_a.m4a" : "trecho_v.mp4";
    var dur = Math.max(0.5, endSec - startSec);
    var inputPath = mountDir + "/" + safeName;
    var stopMountHb = startProgressHeartbeat(
      onProgress,
      L("A montar o ficheiro para cortar (~") + Math.round(fileSizeMb(file)) + " MB)"
    );
    // Mensagem genérica — o tamanho real vai no heartbeat via onProgress nas fases seguintes
    try {
      try {
        await ffmpeg.unmount(mountDir);
      } catch (_) {}
      try {
        await ffmpeg.createDir(mountDir);
      } catch (_) {}
      await ffmpeg.mount("WORKERFS", { blobs: [{ name: safeName, data: file }] }, mountDir);
    } finally {
      stopMountHb();
    }
    onProgress(
      L("A cortar o trecho com FFmpeg (~") +
        Math.max(1, Math.ceil(dur / 60)) +
        L(" min de áudio)…")
    );
    try {
      var args;
      if (opts.audioOnly) {
        // Meet/fMP4: -c:a copy costuma dar ficheiros minúsculos — re-codificar AAC direto
        args = [
          "-ss",
          String(startSec),
          "-t",
          String(dur),
          "-i",
          inputPath,
          "-vn",
          "-sn",
          "-map",
          "0:a:0",
          "-ar",
          "16000",
          "-ac",
          "1",
          "-c:a",
          "aac",
          "-b:a",
          "64k",
          outName,
        ];
        try {
          await ffmpeg.exec(args);
        } catch (mapErr) {
          console.warn("OuviescreviMediaTrim: FFmpeg map a:0 falhou, a tentar sem map", mapErr);
          args = [
            "-ss",
            String(startSec),
            "-t",
            String(dur),
            "-i",
            inputPath,
            "-vn",
            "-sn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            outName,
          ];
          await ffmpeg.exec(args);
        }
      } else {
        args = [
          "-ss",
          String(startSec),
          "-t",
          String(dur),
          "-i",
          inputPath,
          "-c",
          "copy",
          outName,
        ];
        await ffmpeg.exec(args);
      }
      var data = await ffmpeg.readFile(outName);
      var mime = opts.audioOnly ? "audio/mp4" : file.type || "video/mp4";
      var blob = new Blob([data.buffer], { type: mime });
      if (!blob.size) throw new Error(L("Trecho FFmpeg vazio."));
      if (opts.audioOnly) await assertUsefulAudioBlob(blob, dur);
      onProgress(L("Trecho pronto (") + formatBlobMbLabel(blob.size) + ").");
      var base = (file.name || "media").replace(/\.[^.]+$/, "");
      return new File([blob], base + "_trecho." + (opts.audioOnly ? "m4a" : ext), { type: mime });
    } finally {
      try {
        await ffmpeg.deleteFile(outName);
      } catch (_) {}
      try {
        await ffmpeg.unmount(mountDir);
      } catch (_) {}
    }
  }

  /**
   * Fallback: grava áudio em tempo real via Web Audio API.
   * captureStream() em Meet/Chrome devolve muitas vezes faixas de silêncio (~20 KB).
   * MediaElementSource + MediaStreamDestination captura o áudio descodificado de verdade.
   */
  function extractAudioSegmentViaMedia(startSec, endSec, onProgress) {
    onProgress = onProgress || function () {};
    var srcUrl = state.objectUrl;
    if (!srcUrl) return Promise.reject(new Error(L("Pré-visualização do vídeo indisponível.")));
    var mime = pickRecorderMime();
    if (!mime) {
      return Promise.reject(new Error(L("O browser não consegue gravar áudio deste vídeo.")));
    }
    var AC = global.AudioContext || global.webkitAudioContext;
    if (!AC) {
      return Promise.reject(new Error(L("Web Audio API indisponível neste browser.")));
    }
    var segmentSec = Math.max(0.5, endSec - startSec);
    onProgress(
      L("A gravar áudio do trecho (~") +
        Math.max(1, Math.ceil(segmentSec / 60)) +
        L(" min em tempo real — método lento)…")
    );

    return new Promise(function (resolve, reject) {
      stopSegmentPreview();
      var chunks = [];
      var media = document.createElement(state.isVideo ? "video" : "audio");
      media.preload = "auto";
      media.playsInline = true;
      media.controls = false;
      // muted/volume=0 → silêncio no MediaElementSource (Chrome)
      media.muted = false;
      media.volume = 1;
      media.src = srcUrl;
      media.style.cssText = "position:fixed;left:-9999px;width:1px;height:1px;opacity:0;pointer-events:none;";
      document.body.appendChild(media);

      var audioCtx = null;
      var elementSource = null;
      var recorder = null;
      var tickTimer = null;
      var stopTimer = null;
      var startedAt = 0;
      var stopRequested = false;
      var boundTimeUpdate = null;
      var boundEnded = null;
      var maxWaitSec = Math.max(segmentSec + 12, segmentSec * 1.35);
      var minRecordSec = Math.min(segmentSec * 0.85, Math.max(1.2, segmentSec - 0.35));
      var settled = false;

      function fail(err) {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err instanceof Error ? err : new Error(String(err || L("Falha ao gravar áudio."))));
      }

      function succeed(file) {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(file);
      }

      function finishRecording() {
        if (stopRequested) return;
        stopRequested = true;
        try {
          if (recorder && recorder.state !== "inactive") recorder.stop();
        } catch (_) {}
      }

      function cleanup() {
        if (tickTimer) clearInterval(tickTimer);
        tickTimer = null;
        if (stopTimer) clearInterval(stopTimer);
        stopTimer = null;
        if (boundTimeUpdate) {
          media.removeEventListener("timeupdate", boundTimeUpdate);
          boundTimeUpdate = null;
        }
        if (boundEnded) {
          media.removeEventListener("ended", boundEnded);
          boundEnded = null;
        }
        try {
          media.pause();
        } catch (_) {}
        try {
          media.removeAttribute("src");
          media.load();
        } catch (_) {}
        if (media.parentNode) media.parentNode.removeChild(media);
        try {
          if (elementSource) elementSource.disconnect();
        } catch (_) {}
        elementSource = null;
        if (audioCtx) {
          audioCtx.close().catch(function () {});
          audioCtx = null;
        }
      }

      function shouldStopForTimeline() {
        var elapsed = (Date.now() - startedAt) / 1000;
        if (media.ended) return true;
        if (media.currentTime >= endSec - 0.08) {
          return elapsed >= minRecordSec || media.currentTime >= startSec + minRecordSec * 0.5;
        }
        return false;
      }

      function startRecording() {
        chunks = [];
        try {
          recorder.start(400);
        } catch (err) {
          fail(err);
          return;
        }
        startedAt = Date.now();
        tickTimer = setInterval(function () {
          var elapsed = (Date.now() - startedAt) / 1000;
          var pct = Math.min(99, Math.round((elapsed / segmentSec) * 100));
          onProgress(L("A gravar áudio do trecho… ") + pct + "%");
        }, 400);

        boundTimeUpdate = function () {
          if (shouldStopForTimeline()) {
            media.pause();
            finishRecording();
          }
        };
        boundEnded = function () {
          finishRecording();
        };
        media.addEventListener("timeupdate", boundTimeUpdate);
        media.addEventListener("ended", boundEnded);
        stopTimer = setInterval(function () {
          var elapsed = (Date.now() - startedAt) / 1000;
          if (shouldStopForTimeline()) {
            finishRecording();
            return;
          }
          if (elapsed > maxWaitSec) {
            onProgress(L("A fechar extração do trecho…"));
            finishRecording();
          }
        }, 250);

        var playPromise = media.play();
        if (playPromise && playPromise.catch) {
          playPromise.catch(function (err) {
            fail(err);
          });
        }
      }

      function afterSeek() {
        var pos = media.currentTime;
        if (!isFinite(pos) || Math.abs(pos - seekTo) > 2.5) {
          fail(
            new Error(
              L("Não foi possível posicionar o vídeo no início do trecho (gravações Meet por vezes não permitem salto preciso).")
            )
          );
          return;
        }
        if (pos >= endSec - 0.2) {
          fail(new Error(L("O início do trecho está demasiado perto do fim do vídeo.")));
          return;
        }
        startRecording();
      }

      var seekTo = Math.max(0, startSec);

      media.addEventListener("error", function () {
        fail(new Error(L("Falha ao carregar o vídeo para gravar o áudio.")));
      });

      media.addEventListener(
        "loadeddata",
        function onReady() {
          media.removeEventListener("loadeddata", onReady);
          try {
            audioCtx = new AC();
            var dest = audioCtx.createMediaStreamDestination();
            elementSource = audioCtx.createMediaElementSource(media);
            elementSource.connect(dest);
            // Sem ligar a speakers: o utilizador não ouve, mas o áudio chega ao recorder
            recorder = new MediaRecorder(dest.stream, {
              mimeType: mime,
              audioBitsPerSecond: 96000,
            });
          } catch (err) {
            fail(err);
            return;
          }

          recorder.ondataavailable = function (ev) {
            if (ev.data && ev.data.size) chunks.push(ev.data);
          };
          recorder.onerror = function () {
            fail(new Error(L("Falha ao gravar áudio do trecho.")));
          };
          recorder.onstop = function () {
            var blob = new Blob(chunks, { type: mime });
            Promise.resolve(assertUsefulAudioBlob(blob, segmentSec))
              .then(function () {
                onProgress(L("Áudio do trecho pronto (") + formatBlobMbLabel(blob.size) + ").");
                var base = (state.file.name || "media").replace(/\.[^.]+$/, "");
                succeed(new File([blob], base + "_trecho." + mimeToAudioExt(mime), { type: mime }));
              })
              .catch(fail);
          };

          audioCtx
            .resume()
            .catch(function () {})
            .then(function () {
              if (Math.abs(media.currentTime - seekTo) < 0.12 && media.readyState >= 2) {
                afterSeek();
                return;
              }
              var seekDone = false;
              var seekWatch = setTimeout(function () {
                if (seekDone) return;
                seekDone = true;
                media.removeEventListener("seeked", onSeeked);
                afterSeek();
              }, 5000);
              var onSeeked = function () {
                if (seekDone) return;
                seekDone = true;
                clearTimeout(seekWatch);
                media.removeEventListener("seeked", onSeeked);
                afterSeek();
              };
              media.addEventListener("seeked", onSeeked);
              try {
                media.currentTime = seekTo;
              } catch (err) {
                seekDone = true;
                clearTimeout(seekWatch);
                media.removeEventListener("seeked", onSeeked);
                fail(err);
              }
            });
        },
        { once: true }
      );

      try {
        media.load();
      } catch (_) {}
    });
  }

  function estimateSegmentBytes(file, startSec, endSec) {
    var totalSec = Math.max(1, state.duration || endSec - startSec || 1);
    var seg = Math.max(0.5, endSec - startSec);
    return Math.ceil(file.size * (seg / totalSec) * 1.2);
  }

  function minUsefulAudioBytes(segmentSec) {
    var sec = Math.max(0.5, segmentSec || 0.5);
    return Math.max(MIN_AUDIO_BYTES_FLOOR, Math.round(sec * MIN_AUDIO_BYTES_PER_SEC));
  }

  async function assertUsefulAudioBlob(blob, segmentSec) {
    var size = blob && blob.size ? blob.size : 0;
    var need = minUsefulAudioBytes(segmentSec);
    if (size < need) {
      throw new Error(
        L("O áudio do trecho ficou quase vazio (") +
          Math.max(1, Math.round(size / 1024)) +
          L(" KB) — tipicamente silêncio (falha comum em gravações Meet). ") +
          L("Clica «Primeiros 15 min», espera a extração FFmpeg terminar, e tenta no Chrome/Edge.")
      );
    }
    return assertAudioHasEnergy(blob);
  }

  /**
   * Byte-size não deteta WAV PCM silencioso (~mesmo tamanho). Mede pico/RMS via Web Audio.
   * Se o decode falhar, não bloqueia (já passou o tamanho mínimo).
   */
  async function measureAudioEnergy(blob) {
    if (!blob || !blob.size) return { peak: 0, rms: 0 };
    var AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    var ctx = new AudioCtx();
    try {
      var ab = await blob.arrayBuffer();
      var buf = await ctx.decodeAudioData(ab.slice(0));
      var ch = buf.numberOfChannels > 0 ? buf.getChannelData(0) : null;
      if (!ch || !ch.length) return { peak: 0, rms: 0 };
      var step = Math.max(1, Math.floor(ch.length / 250000));
      var sum = 0;
      var peak = 0;
      var n = 0;
      for (var i = 0; i < ch.length; i += step) {
        var v = Math.abs(ch[i]);
        sum += v * v;
        if (v > peak) peak = v;
        n++;
      }
      return { peak: peak, rms: Math.sqrt(sum / Math.max(n, 1)) };
    } finally {
      try {
        await ctx.close();
      } catch (_) {}
    }
  }

  async function assertAudioHasEnergy(blob) {
    try {
      var e = await measureAudioEnergy(blob);
      if (!e) return;
      // Silêncio quase total: Whisper inventa slogans PT («A CIDADE NO BRASIL», etc.)
      if (e.peak < 0.008 && e.rms < 0.0015) {
        throw new Error(
          L("O áudio extraído no browser parece silêncio (sem energia útil). ") +
            L("Tenta «Só um trecho» (ex.: primeiros 15 min) ou outro browser (Chrome/Edge).")
        );
      }
    } catch (err) {
      if (err && /silêncio|quase vazio|sem energia/i.test(String(err.message || ""))) {
        throw err;
      }
      console.warn("OuviescreviMediaTrim: verificação de energia ignorada", err);
    }
  }

  function formatBlobMbLabel(size) {
    if (size < 100 * 1024) return Math.max(1, Math.round(size / 1024)) + " KB";
    var mb = size / (1024 * 1024);
    return (mb >= 10 ? Math.round(mb) : mb.toFixed(1)) + " MB";
  }

  function maxUploadBytes() {
    return Math.max(1, state.maxFileMb || 500) * 1024 * 1024;
  }

  /**
   * Corte no browser.
   * Transcrição (audioOnly): só áudio — nunca enviar 200 MB de vídeo.
   * Legendagem: pode cortar vídeo.
   */
  async function trimClientSide(file, startSec, endSec, onProgress, opts) {
    onProgress = onProgress || function () {};
    opts = opts || {};
    var wantAudio = !!opts.audioOnly;
    var segmentSec = Math.max(0.5, endSec - startSec);
    var largeFile = file.size > WASM_TRIM_MAX_BYTES;
    var lastErr = null;

    if (largeFile && isMp4LikeFile(file)) {
      if (wantAudio) {
        // Meet/fMP4: FFmpeg AAC costuma ser mais fiável que WebAV para só-áudio
        try {
          onProgress(L("A extrair áudio do trecho com FFmpeg…"));
          var ffAudio = await extractSegmentViaFfmpegMount(file, startSec, endSec, onProgress, {
            audioOnly: true,
          });
          await assertUsefulAudioBlob(ffAudio, segmentSec);
          return ffAudio;
        } catch (err) {
          lastErr = err;
          console.warn("OuviescreviMediaTrim: FFmpeg áudio falhou", err);
          onProgress(L("FFmpeg falhou — a tentar corte rápido (WebAV)…"));
        }
        try {
          var webAvAudio = await extractSegmentViaWebAV(file, startSec, endSec, onProgress, {
            audioOnly: true,
          });
          await assertUsefulAudioBlob(webAvAudio, segmentSec);
          return webAvAudio;
        } catch (err) {
          lastErr = err;
          console.warn("OuviescreviMediaTrim: WebAV áudio falhou", err);
        }
        if (segmentSec <= MEDIA_RECORDER_MAX_SEC) {
          onProgress(
            L("A gravar só o áudio em tempo real (~") +
              Math.max(1, Math.ceil(segmentSec / 60)) +
              L(" min). Não feches a página…")
          );
          return extractAudioSegmentViaMedia(startSec, endSec, onProgress);
        }
        var detailAudio = lastErr && lastErr.message ? ": " + lastErr.message : "";
        throw new Error(
          L("Não foi possível extrair o áudio deste trecho") +
            detailAudio +
            L(". Tenta um trecho ≤ 15 min ou comprime o vídeo antes.")
        );
      }

      // Legendagem / vídeo: cortar trecho de vídeo
      try {
        var videoSeg = await extractSegmentViaWebAV(file, startSec, endSec, onProgress, {
          audioOnly: false,
        });
        if (videoSeg.size > maxUploadBytes()) {
          throw new Error(
            L("O trecho ainda fica com ~") +
              Math.round(videoSeg.size / (1024 * 1024)) +
              L(" MB (limite ") +
              state.maxFileMb +
              L(" MB). Escolhe um trecho mais curto.")
          );
        }
        return videoSeg;
      } catch (err) {
        lastErr = err;
        console.warn("OuviescreviMediaTrim: WebAV vídeo falhou", err);
        onProgress(L("Corte WebAV falhou — a tentar FFmpeg…"));
      }
      try {
        return await extractSegmentViaFfmpegMount(file, startSec, endSec, onProgress, {
          audioOnly: false,
        });
      } catch (err) {
        lastErr = err;
        console.warn("OuviescreviMediaTrim: FFmpeg vídeo falhou", err);
      }
    }

    if (!largeFile) {
      try {
        var ffmpeg = await loadFfmpeg(onProgress);
        var fetchFile = ffmpeg._fetchFile;
        var ext = (file.name.split(".").pop() || "mp4").toLowerCase();
        var inName = "input." + ext;
        var outName = wantAudio ? "trecho.wav" : "trecho." + ext;
        onProgress(
          wantAudio
            ? L("A extrair só o áudio do trecho no browser…")
            : L("A cortar o trecho no browser…")
        );
        await ffmpeg.writeFile(inName, await fetchFile(file));
        var args;
        if (wantAudio) {
          args = [
            "-ss",
            String(startSec),
            "-to",
            String(endSec),
            "-i",
            inName,
            "-vn",
            "-sn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            outName,
          ];
          await ffmpeg.exec(args);
        } else {
          args = ["-ss", String(startSec), "-to", String(endSec), "-i", inName, "-c", "copy", outName];
          try {
            await ffmpeg.exec(args);
          } catch (err) {
            args = [
              "-ss",
              String(startSec),
              "-to",
              String(endSec),
              "-i",
              inName,
              "-c:v",
              "libx264",
              "-preset",
              "ultrafast",
              "-crf",
              "28",
              "-c:a",
              "aac",
              outName,
            ];
            await ffmpeg.exec(args);
          }
        }
        var data = await ffmpeg.readFile(outName);
        var mime = wantAudio ? "audio/wav" : file.type || "application/octet-stream";
        var blob = new Blob([data.buffer], { type: mime });
        if (wantAudio) await assertUsefulAudioBlob(blob, segmentSec);
        var base = (file.name || "media").replace(/\.[^.]+$/, "");
        var outExt = wantAudio ? "wav" : ext;
        return new File([blob], base + "_trecho." + outExt, { type: mime });
      } catch (err) {
        lastErr = err;
        console.warn("OuviescreviMediaTrim: FFmpeg falhou", err);
      }
    }

    if (wantAudio && segmentSec <= MEDIA_RECORDER_MAX_SEC) {
      onProgress(
        L("A gravar só o áudio em tempo real (~") +
          Math.max(1, Math.ceil(segmentSec / 60)) +
          L(" min). Não feches a página…")
      );
      return extractAudioSegmentViaMedia(startSec, endSec, onProgress);
    }

    var estMb = Math.round(estimateSegmentBytes(file, startSec, endSec) / (1024 * 1024));
    var detail = lastErr && lastErr.message ? ": " + lastErr.message : "";
    throw new Error(
      L("Não foi possível cortar este trecho no browser") +
        detail +
        L(". Tenta Chrome/Edge, um trecho mais curto (estimativa ~") +
        estMb +
        L(" MB), ou comprime o vídeo antes de enviar.")
    );
  }

  function isLikelyVideoFile(file) {
    if (!file) return false;
    var type = (file.type || "").toLowerCase();
    if (type.indexOf("video/") === 0) return true;
    var ext = (file.name.split(".").pop() || "").toLowerCase();
    return (
      ["mp4", "mov", "m4v", "mkv", "avi", "webm", "ts", "m2ts", "flv"].indexOf(ext) >= 0
    );
  }

  function probeFileDuration(file) {
    return new Promise(function (resolve) {
      if (!file) {
        resolve(0);
        return;
      }
      var isVideo = isLikelyVideoFile(file);
      var el = document.createElement(isVideo ? "video" : "audio");
      el.preload = "metadata";
      el.muted = true;
      if (isVideo) el.playsInline = true;
      var url = URL.createObjectURL(file);
      el.src = url;
      el.onloadedmetadata = function () {
        var d = el.duration;
        URL.revokeObjectURL(url);
        resolve(isFinite(d) ? d : 0);
      };
      el.onerror = function () {
        URL.revokeObjectURL(url);
        resolve(0);
      };
    });
  }

  function shouldExtractFullAudioForTranscribe(file, opts) {
    if (!opts || !opts.audioOnly) return false;
    if (!isLikelyVideoFile(file)) return false;
    // Vídeos médios/grandes: extrair áudio no browser (upload rápido). Se o resultado
    // vier vazio, o index.html reenvia o MP4 original uma vez (fiabilidade).
    return isOverUploadLimit(file) || fileSizeMb(file) >= FULL_FILE_AUDIO_EXTRACT_MIN_MB;
  }

  function ensureDuration(onProgress) {
    if (state.duration > 0) return Promise.resolve(state.duration);
    if (state.durationPromise) {
      if (onProgress) onProgress(L("A ler a duração do vídeo…"));
      return state.durationPromise;
    }
    return Promise.resolve(0);
  }

  async function prepareForUpload(file, onProgress, opts) {
    opts = opts || {};
    if (state.visible && isSameFile(state.file, file) && !(state.duration > 0)) {
      await ensureDuration(onProgress);
    }
    var sel = getSelection();
    if (!state.visible || !isSameFile(state.file, file)) {
      // Painel não visível: mesmo assim extrair áudio em vídeos grandes (transcrição).
      if (shouldExtractFullAudioForTranscribe(file, opts)) {
        onProgress(L("A extrair o áudio no browser (mais rápido que enviar o vídeo inteiro)…"));
        var durHint = state.duration > 0 && isSameFile(state.file, file) ? state.duration : 0;
        if (!(durHint > 0)) {
          // Sem duração no state — trimClientSide precisa de start/end; ler metadata
          durHint = await probeFileDuration(file);
        }
        if (!(durHint > 0)) {
          throw new Error(L("Não foi possível ler a duração do vídeo para extrair o áudio."));
        }
        try {
          var extracted = await trimClientSide(file, 0, durHint, onProgress, { audioOnly: true });
          return { file: extracted, trimmed: true, fullFileAudio: true };
        } catch (err) {
          // Extração silenciosa/falhada: enviar o vídeo original se ainda couber no limite
          if (!isOverUploadLimit(file)) {
            console.warn("OuviescreviMediaTrim: extract completo falhou — fallback vídeo", err);
            onProgress(
              L("Extração de áudio falhou — a enviar o vídeo original (mais lento, mas fiável)…")
            );
            return { file: file, trimmed: false, extractFallback: true };
          }
          throw err;
        }
      }
      return { file: file, trimmed: false };
    }
    // «Ficheiro completo»: extrair áudio se for vídeo grande (transcrição) ou acima do limite
    if (sel.mode === "full") {
      if (!isOverUploadLimit(file) && !shouldExtractFullAudioForTranscribe(file, opts)) {
        return { file: file, trimmed: false };
      }
      if (!state.duration || state.duration < 1) {
        throw new Error(L("Não foi possível ler a duração do vídeo para extrair o áudio completo."));
      }
      onProgress(
        opts.audioOnly
          ? L("A extrair o áudio no browser (mais rápido que enviar ") +
            Math.round(fileSizeMb(file)) +
            L(" MB de vídeo)…")
          : L("A extrair o áudio do ficheiro completo no browser…")
      );
      try {
        var fullAudio = await trimClientSide(file, 0, state.duration, onProgress, {
          audioOnly: !!opts.audioOnly,
        });
        return { file: fullAudio, trimmed: true, fullFileAudio: true };
      } catch (err) {
        if (opts.audioOnly && !isOverUploadLimit(file)) {
          console.warn("OuviescreviMediaTrim: extract completo falhou — fallback vídeo", err);
          onProgress(
            L("Extração de áudio falhou — a enviar o vídeo original (mais lento, mas fiável)…")
          );
          return { file: file, trimmed: false, extractFallback: true };
        }
        throw new Error(
          (err && err.message) ||
            L("Não foi possível extrair o áudio completo. Tenta «Só um trecho» (ex.: primeiros 15 min).")
        );
      }
    }
    if (!sel.isValid) {
      throw new Error(L("Trecho inválido — ajusta início e fim."));
    }
    if (shouldTrimClientSide(file, sel)) {
      try {
        var trimmed = await trimClientSide(file, sel.startSec, sel.endSec, onProgress, {
          audioOnly: !!opts.audioOnly,
        });
        return { file: trimmed, trimmed: true };
      } catch (err) {
        console.warn("OuviescreviMediaTrim: corte no browser falhou", err);
        // Fail-closed: não enviar vídeo grande completo (timeouts + custo)
        if (
          isOverUploadLimit(file) ||
          file.size > WASM_TRIM_MAX_BYTES ||
          fileSizeMb(file) >= CLIENT_TRIM_MIN_MB
        ) {
          throw new Error(
            (err && err.message) ||
              L("Não foi possível cortar no browser. Escolhe um trecho mais curto (ex.: primeiros 15 min) ou comprime o vídeo antes de enviar — não enviamos o ficheiro completo.")
          );
        }
        onProgress(
          L("Corte local falhou — a enviar ficheiro (") +
            Math.round(fileSizeMb(file)) +
            L(" MB). O servidor usa só o trecho.")
        );
        return { file: file, trimmed: false, trimStart: sel.startSec, trimEnd: sel.endSec, fallbackServerTrim: true };
      }
    }
    return { file: file, trimmed: false, trimStart: sel.startSec, trimEnd: sel.endSec };
  }

  function probeDuration(file, objectUrl, isVideo) {
    return new Promise(function (resolve) {
      if (!file) {
        resolve(0);
        return;
      }
      var el = document.createElement(isVideo ? "video" : "audio");
      el.preload = "metadata";
      el.muted = true;
      if (isVideo) el.playsInline = true;
      var url = objectUrl || URL.createObjectURL(file);
      var revoke = !objectUrl;
      var done = function (value) {
        if (revoke) URL.revokeObjectURL(url);
        resolve(value);
      };
      el.onloadedmetadata = function () {
        var d = el.duration;
        done(isFinite(d) ? d : 0);
      };
      el.onerror = function () {
        done(0);
      };
      el.src = url;
    });
  }

  function watchDuration(file, objectUrl, isVideo) {
    var token = file;
    state.durationPromise = new Promise(function (resolve) {
      function finish(d) {
        if (state.file !== token || !state.visible) {
          resolve(0);
          return;
        }
        if (d > 0) applyKnownDuration(d);
        else {
          state.durationPending = false;
          renderMeta();
          global.dispatchEvent(new CustomEvent("oe-trim-change", { detail: getSelection() }));
        }
        resolve(d > 0 ? d : 0);
      }
      if (isVideo) {
        var preview = $("uploadVideoPreview");
        if (preview && (preview.currentSrc || preview.getAttribute("src"))) {
          var ready = preview.duration;
          if (isFinite(ready) && ready > 0) {
            finish(ready);
            return;
          }
          var onMeta = function () {
            preview.removeEventListener("loadedmetadata", onMeta);
            preview.removeEventListener("error", onErr);
            var dd = preview.duration;
            finish(isFinite(dd) ? dd : 0);
          };
          var onErr = function () {
            preview.removeEventListener("loadedmetadata", onMeta);
            preview.removeEventListener("error", onErr);
            probeDuration(file, objectUrl, isVideo).then(finish);
          };
          if (preview._oeDurWatch) {
            preview.removeEventListener("loadedmetadata", preview._oeDurWatch);
            preview.removeEventListener("error", preview._oeDurWatchErr);
          }
          preview._oeDurWatch = onMeta;
          preview._oeDurWatchErr = onErr;
          preview.addEventListener("loadedmetadata", onMeta);
          preview.addEventListener("error", onErr);
          return;
        }
      }
      probeDuration(file, objectUrl, isVideo).then(finish);
    });
    return state.durationPromise;
  }

  function previewDurationSec() {
    var preview = $("uploadVideoPreview");
    if (!preview) return 0;
    var d = preview.duration;
    return isFinite(d) && d > 0 ? d : 0;
  }

  function needsLargeFileChoice(file) {
    if (!file) return false;
    if (fileSizeMb(file) > SIZE_THRESHOLD_MB || isOverUploadLimit(file)) return true;
    if (state.visible && isSameFile(state.file, file) && state.duration > DURATION_THRESHOLD_SEC) {
      return true;
    }
    return previewDurationSec() > DURATION_THRESHOLD_SEC;
  }

  function shouldHoldForChoice(file) {
    if (!file) return false;
    if (state.visible && isSameFile(state.file, file)) return false;
    if (fileSizeMb(file) > SIZE_THRESHOLD_MB || isOverUploadLimit(file)) return true;
    var d = previewDurationSec();
    if (d > DURATION_THRESHOLD_SEC) return true;
    if (d > 0) return false;
    // Vídeo ainda sem duração no preview: espera o metadata antes de enviar.
    return isLikelyVideoFile(file);
  }

  function isChoicePanelOpen(file) {
    return !!(
      state.visible &&
      file &&
      isSameFile(state.file, file) &&
      $("oeTrimPanel") &&
      !$("oeTrimPanel").classList.contains("hidden")
    );
  }

  function openChoicePanel(file, durationSec, objectUrl, isVideo) {
    if (!objectUrl) objectUrl = URL.createObjectURL(file);
    showPanel(file, durationSec || 0, objectUrl, isVideo);
    if (!(durationSec > 0)) watchDuration(file, objectUrl, isVideo);
  }

  function onFileSelected(file, opts) {
    opts = opts || {};
    state.maxFileMb =
      global.OuviescreviAPI && global.OuviescreviAPI.getMaxFileSizeMb
        ? global.OuviescreviAPI.getMaxFileSizeMb()
        : 500;
    if (!file) {
      hidePanel();
      return Promise.resolve();
    }
    var sizeMb = fileSizeMb(file);
    var objectUrl = opts.objectUrl || null;
    var isVideo = !!opts.isVideo;
    var known = isVideo ? previewDurationSec() : 0;
    var offerBySize = sizeMb > SIZE_THRESHOLD_MB || isOverUploadLimit(file);

    // Ficheiro grande ou duração já conhecida no preview: painel já.
    if (offerBySize || shouldOfferTrim(known, sizeMb)) {
      openChoicePanel(file, known, objectUrl, isVideo);
      return Promise.resolve();
    }

    // Vídeo: as opções aparecem no instante em que o preview souber a duração.
    if (isVideo) {
      if (!objectUrl) objectUrl = URL.createObjectURL(file);
      var preview = $("uploadVideoPreview");
      if (preview) {
        var token = file;
        return new Promise(function (resolve) {
          var finish = function (durationSec) {
            if (state.file && state.file !== token && !isSameFile(state.file, token)) {
              resolve();
              return;
            }
            if (shouldOfferTrim(durationSec, sizeMb) || isOverUploadLimit(file)) {
              openChoicePanel(file, durationSec, objectUrl, true);
            } else {
              hidePanel();
            }
            resolve();
          };
          var ready = previewDurationSec();
          if (ready > 0) {
            finish(ready);
            return;
          }
          var onMeta = function () {
            preview.removeEventListener("loadedmetadata", onMeta);
            preview.removeEventListener("error", onErr);
            var d = preview.duration;
            finish(isFinite(d) ? d : 0);
          };
          var onErr = function () {
            preview.removeEventListener("loadedmetadata", onMeta);
            preview.removeEventListener("error", onErr);
            probeDuration(file, objectUrl, true).then(finish);
          };
          preview.addEventListener("loadedmetadata", onMeta);
          preview.addEventListener("error", onErr);
          // Se o metadata já correu entre o check e o listener
          ready = previewDurationSec();
          if (ready > 0) {
            preview.removeEventListener("loadedmetadata", onMeta);
            preview.removeEventListener("error", onErr);
            finish(ready);
          }
        });
      }
    }

    return probeDuration(file, objectUrl, isVideo).then(function (durationSec) {
      if (!shouldOfferTrim(durationSec, sizeMb) && !isOverUploadLimit(file)) {
        hidePanel();
        return;
      }
      openChoicePanel(file, durationSec, objectUrl, isVideo);
    });
  }

  function setMaxFileMb(mb) {
    state.maxFileMb = mb || 500;
    updateForceNote();
  }

  global.OuviescreviMediaTrim = {
    onFileSelected: onFileSelected,
    shouldHoldForChoice: shouldHoldForChoice,
    isChoicePanelOpen: isChoicePanelOpen,
    hide: hidePanel,
    getSelection: getSelection,
    appendToFormData: appendToFormData,
    prepareForUpload: prepareForUpload,
    canUploadFile: canUploadFile,
    uploadBlockReason: uploadBlockReason,
    setMaxFileMb: setMaxFileMb,
    shouldTrimClientSide: shouldTrimClientSide,
    preloadTrimEngines: preloadTrimEngines,
  };
})(window);
