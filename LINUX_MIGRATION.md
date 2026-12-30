# Guía Paso a Paso: Migrar CH Buscador IA a Linux + ROCm (AMD RX 6600)

Esta guía está pensada para alguien que **nunca usó Linux**, manteniendo **Windows intacto en Dual-Boot** para jugar y usando **Ubuntu 24.04 LTS + ROCm** para entrenar y separar audio en tu RX 6600 (5×–15× más rápido que Windows DirectML, con `BS-Roformer-SW`, `HTDemucs 6s` y `YourMT3+` corriendo nativos en GPU).

---

## 1. Qué Linux elegir

- **Recomendado #1: Ubuntu 24.04 LTS (Desktop, 64-bit)**
  - Es el sistema que **AMD soporta oficialmente para ROCm** (cero dolores de cabeza con librerías).
  - Interfaz muy intuitiva, tienda de apps gráfica y enorme comunidad.
  - Descarga oficial: `https://ubuntu.com/download/desktop` (elegir **Ubuntu 24.04 LTS**).
- *(Alternativa: **Linux Mint 22 Cinnamon** está basado en Ubuntu 24.04 y se ve casi igual a Windows 10/11, pero Ubuntu 24.04 LTS tiene la instalación de ROCm más directa y probada).*

---

## 2. Qué necesitás antes de empezar

1. **Un pendrive USB de 8 GB o más** (se va a formatear para poner el instalador de Ubuntu).
2. **120–150 GB libres en un SSD** (para Ubuntu + ROCm + cachés de entrenamiento en `ext4`, que es mucho más rápido que NTFS).
   - Tus canciones y el proyecto en **`E:\` NO se tocan ni se borran**: Linux lee discos NTFS de Windows sin problema.
3. **Rufus** en Windows (`https://rufus.ie`) para grabar el archivo `.iso` de Ubuntu en el pendrive.
4. **Desactivar "Inicio rápido" (Fast Startup) en Windows** *(muy importante en dual-boot)*:
   - Abrí **Panel de control → Opciones de energía → Elegir el comportamiento de los botones de inicio/apagado → Cambiar la configuración actualmente no disponible** → desmarcá **Activar inicio rápido** → Guardar.
   - Esto evita que Windows deje el disco `E:\` bloqueado en modo "solo lectura" cuando entrás a Ubuntu.

---

## 3. Instalar Ubuntu 24.04 LTS en Dual-Boot (sin borrar Windows)

1. **Hacer lugar en tu SSD (desde Windows):**
   - Clic derecho en el botón Inicio → **Administración de discos**.
   - Elegí el SSD donde tengas espacio → clic derecho → **Reducir volumen** → poné `130000` MB (~130 GB). Dejá ese espacio como **No asignado** (no hace falta formatearlo).
2. **Grabar el pendrive:**
   - Abrí **Rufus**, elegí tu pendrive, seleccioná el `.iso` de Ubuntu 24.04 LTS, dejá todo por defecto (GPT/UEFI) y dale **Empezar**.
3. **Arrancar desde el pendrive:**
   - Reiniciá la PC y tocá la tecla de Boot Menu de tu motherboard (suele ser `F8`, `F11`, `F12` o `Del`) y elegí el pendrive USB.
4. **En el instalador de Ubuntu:**
   - Idioma: **Español**.
   - Tipo de instalación: elegí **"Instalar Ubuntu junto a Windows Boot Manager"** (te va a ofrecer automáticamente usar el espacio libre que dejaste, sin tocar Windows ni `E:\`).
   - Creá tu usuario y contraseña (recordala, te la pide para `sudo`).
   - Al terminar, reiniciá y sacá el pendrive. A partir de ahora, al prender la PC te aparece un menú simple donde elegís **Ubuntu** o **Windows**.

---

## 4. Activar AMD ROCm en tu RX 6600 (en la terminal de Ubuntu)

Abrí la app **Terminal** en Ubuntu (`Ctrl + Alt + T`) y pegá estos bloques uno por uno:

### Paso 4.1 — Darle permiso a tu usuario para usar la GPU
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y wget curl git
sudo usermod -aG render,video $USER
```

### Paso 4.2 — Instalar el repositorio y librerías oficiales de AMD ROCm
```bash
sudo mkdir --parents --mode=0755 /etc/apt/keyrings
wget https://repo.radeon.com/rocm/rocm.gpg -O /etc/apt/keyrings/rocm.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/apt/rocm ubuntu main" | sudo tee /etc/apt/sources.list.d/rocm.list
sudo apt update
sudo apt install -y rocm-libs rocminfo
echo -e "/opt/rocm/lib\n/opt/rocm/lib64" | sudo tee /etc/ld.so.conf.d/rocm.conf
sudo ldconfig
```

### Paso 4.3 — Reiniciar la PC
```bash
sudo reboot
```
*(Necesario para que el usuario tome los grupos `render` y `video` y se carguen las librerías ROCm).*

---

## 5. Instalar Google Antigravity IDE en Ubuntu

Una vez de vuelta en Ubuntu, abrí la Terminal (`Ctrl + Alt + T`) y ejecutá:

```bash
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://us-central1-apt.pkg.dev/doc/repo-signing-key.gpg | sudo gpg --dearmor -o /etc/apt/keyrings/antigravity-repo-key.gpg
echo "deb [signed-by=/etc/apt/keyrings/antigravity-repo-key.gpg] https://us-central1-apt.pkg.dev/ packages/antigravity-debian main" | sudo tee /etc/apt/sources.list.d/antigravity.list
sudo apt update
sudo apt install -y antigravity
```

- Abrí **Antigravity** desde el menú de aplicaciones (o escribiendo `antigravity` en la terminal) e iniciá sesión con tu misma cuenta de Google.

---

## 6. Conectar tu disco `E:\` y preparar el proyecto en 1 comando

1. En Ubuntu abrí el explorador de archivos (**Archivos**) y hacé clic una vez en tu disco `E:` (el que tiene `Canciones Guitar Hero`) para montarlo.
   - *(Opcional recomendado para que siempre esté en `/mnt/e`: en la terminal corré `lsblk -f` para ver la partición de `E:`, por ejemplo `/dev/sdb1`, y montala con `sudo mkdir -p /mnt/e && sudo mount /dev/sdb1 /mnt/e` — o desde la app gráfica **Discos** de Ubuntu activá "Montar al inicio" en `/mnt/e`).*
2. **Recomendación de velocidad:** copiá la carpeta `song-finder-clone-hero` a tu carpeta personal de Linux (`~/proyectos/song-finder-clone-hero`) para que el código y los cachés corran en `ext4` (mucho más rápido), mientras las canciones pesadas de Rock Band / Clone Hero se leen directo desde `/mnt/e/Canciones Guitar Hero`:
   ```bash
   mkdir -p ~/proyectos
   cp -r "/mnt/e/Canciones Guitar Hero/custom/Canciones creadas con IA/song-finder-clone-hero" ~/proyectos/
   ```
   *(Podés borrar la copia de `ml/.venv` de Windows dentro de `~/proyectos/song-finder-clone-hero/ml/.venv` porque Linux va a crear su propio `.venv_rocm`).*
3. Ejecutá el script automático que ya dejé preparado en el repo:
   ```bash
   cd ~/proyectos/song-finder-clone-hero
   bash ml/setup_linux_rocm.sh
   ```
   Al finalizar te tiene que imprimir:
   `GPU disponible: True` y `ComplexFloat FFT en GPU OK` — esa es la prueba de que tu **RX 6600 está corriendo al 100% con ROCm** (incluyendo `BS-Roformer-SW` y `HTDemucs 6s` en GPU).

---

## 7. Abrir el proyecto en Antigravity y arrancar V8

1. Abrí **Antigravity** en Ubuntu → **File → Open Folder** → `~/proyectos/song-finder-clone-hero`.
2. Si tus canciones están montadas en `/mnt/e`, el archivo `ml/config.py` ya las detecta automáticamente (y si las montaste en otra ruta, solo ponés `export CHB_E_DRIVE="/ruta/a/tu/disco"` en `~/.bashrc`).
3. Me avisás desde Antigravity en Ubuntu (*"Ya estoy en Linux con ROCm andando, pasemos a V8"*) y arrancamos directo con:
   - Separación en GPU con **`BS-Roformer-SW`** + **`Mel-Band RoFormer Guitar`**
   - Transcripción de guitarra con **`YourMT3+`**
   - Clasificador CQT de **`tom1 / tom2 / floor_tom`** y entrenamiento 100% sobre mezclas reales separadas.
