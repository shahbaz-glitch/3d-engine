name: Build 3D Engine APK

on:
  push:
    branches: [ main ]
  workflow_dispatch:

env:
  COMPILE_SDK: "36"
  TARGET_SDK: "36"
  MIN_SDK: "26"
  BUILD_TOOLS: "36.1.0"
  AGP_VERSION: "9.4.0"
  GRADLE_VERSION: "9.8.2"
  NDK_VERSION: "30.0.16248370"
  SDL3_VERSION: "3.4.18"

jobs:
  build-apk:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout Repo
        uses: actions/checkout@v5

      - name: Verify Repo Files
        run: |
          echo "=== Repo Root Files ==="
          ls -la
          if [ ! -f "CMakeLists.txt" ]; then
            FOUND_CMAKE=$(find . -maxdepth 1 -iname "cmakelists.txt" | head -n 1)
            if [ -n "$FOUND_CMAKE" ]; then
              echo "Renaming $FOUND_CMAKE -> CMakeLists.txt"
              mv "$FOUND_CMAKE" CMakeLists.txt
            else
              echo "ERROR: CMakeLists.txt repo ke root mein nahi mili!"
              find . -maxdepth 3 -not -path './.git*'
              exit 1
            fi
          fi
          if [ ! -f "main.cpp" ]; then
            echo "ERROR: main.cpp repo ke root mein nahi mili!"
            find . -maxdepth 3 -not -path './.git*'
            exit 1
          fi

      - name: Setup JDK 21
        uses: actions/setup-java@v5
        with:
          distribution: temurin
          java-version: "21"

      - name: Setup Gradle
        uses: gradle/actions/setup-gradle@v5
        with:
          gradle-version: ${{ env.GRADLE_VERSION }}

      - name: Install Android SDK, Build Tools & NDK
        run: |
          sudo apt-get update
          sudo apt-get install -y ninja-build clang libc++-dev libc++abi-dev

          yes | $ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager --licenses || true
          $ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager \
            "platforms;android-${COMPILE_SDK}" \
            "build-tools;${BUILD_TOOLS}" \
            "cmake;3.31.6"

          $ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager --channel=3 "ndk;${NDK_VERSION}" || \
          $ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager "ndk;${NDK_VERSION}"

          echo "NDK_HOME=$ANDROID_HOME/ndk/${NDK_VERSION}" >> $GITHUB_ENV

      - name: Resolve Latest Filament Release Tag
        id: filament_meta
        run: |
          TAG=$(curl -s https://api.github.com/repos/google/filament/releases/latest | grep '"tag_name":' | sed -E 's/.*"([^"]+)".*/\1/')
          echo "tag=${TAG:-main}" >> $GITHUB_OUTPUT
          echo "Using Filament: ${TAG:-main}"

      - name: Restore Filament Cache (arm64-v8a + gltfio + iblprefilter)
        id: cache-filament
        uses: actions/cache/restore@v5
        with:
          path: prebuilt/filament-arm64
          key: filament-arm64-${{ steps.filament_meta.outputs.tag }}-ndk-${{ env.NDK_VERSION }}-gles32-full-v6

      - name: Build Filament (arm64-v8a, OpenGL ES 3.2 + filagui + gltfio + iblprefilter)
        if: steps.cache-filament.outputs.cache-hit != 'true'
        run: |
          git clone --depth 1 --branch "${{ steps.filament_meta.outputs.tag }}" \
            https://github.com/google/filament.git third_party/filament

          # 1. Host tools (matc, resgen, cmgen, uberz)
          cmake -S third_party/filament -B third_party/filament/out/cmake-release -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER=clang \
            -DCMAKE_CXX_COMPILER=clang++ \
            -DFILAMENT_SKIP_SAMPLES=ON \
            -DFILAMENT_SKIP_SDL2=ON \
            -DFILAMENT_SUPPORTS_VULKAN=OFF
          cmake --build third_party/filament/out/cmake-release --target matc resgen cmgen uberz -j$(nproc)

          # Auto-detect ImportExecutables-Release.cmake
          IMPORT_FILE=$(find third_party/filament -name "ImportExecutables-Release.cmake" | head -n 1)
          if [ -z "$IMPORT_FILE" ]; then
            echo "ERROR: ImportExecutables-Release.cmake not found!"
            exit 1
          fi
          IMPORT_DIR=$(dirname "${IMPORT_FILE#third_party/filament/}")
          echo "Found ImportExecutables: $IMPORT_FILE -> IMPORT_EXECUTABLES_DIR=$IMPORT_DIR"

          # 2. Android arm64-v8a static libraries (core + UI + 3D models + GPU HDRI reflections)
          cmake -S third_party/filament -B build-filament-android -G Ninja \
            -DCMAKE_TOOLCHAIN_FILE="$NDK_HOME/build/cmake/android.toolchain.cmake" \
            -DANDROID_ABI=arm64-v8a \
            -DANDROID_PLATFORM=android-${MIN_SDK} \
            -DANDROID_STL=c++_shared \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
            -DIMPORT_EXECUTABLES_DIR="$IMPORT_DIR" \
            -DFILAMENT_SKIP_SAMPLES=ON \
            -DFILAMENT_SKIP_SDL2=ON \
            -DFILAMENT_SUPPORTS_VULKAN=OFF

          TARGETS="filament backend filagui imgui ibl ktxreader image camutils gltfio_core"
          for opt in filament-iblprefilter uberarchive; do
            if ninja -C build-filament-android -t query "$opt" >/dev/null 2>&1; then
              TARGETS="$TARGETS $opt"
            fi
          done
          echo "Building Filament targets: $TARGETS"
          cmake --build build-filament-android --target $TARGETS -j$(nproc)

          # 3. Collect built .a archives and all headers cleanly
          mkdir -p prebuilt/filament-arm64/lib/arm64-v8a
          mkdir -p prebuilt/filament-arm64/include/imgui
          mkdir -p prebuilt/filament-arm64/include/stb

          find build-filament-android -name "*.a" -exec cp -n {} prebuilt/filament-arm64/lib/arm64-v8a/ \;

          cp -r third_party/filament/filament/include/. prebuilt/filament-arm64/include/
          cp -r third_party/filament/filament/backend/include/. prebuilt/filament-arm64/include/
          for lib_inc in third_party/filament/libs/*/include; do
            [ -d "$lib_inc" ] && cp -r "$lib_inc/." prebuilt/filament-arm64/include/
          done
          find third_party/filament/third_party/imgui -maxdepth 2 -name "*.h" -exec cp -n {} prebuilt/filament-arm64/include/imgui/ \;
          find third_party/filament/third_party/stb -maxdepth 2 -name "*.h" -exec cp -n {} prebuilt/filament-arm64/include/stb/ \;

          # 4. Verify PlatformEGL symbols exist in libbackend.a; compile fallback if CMake skipped it
          python3 - << 'PYEOF'
          import glob, json, os, shlex, subprocess, sys

          ndk = os.environ["NDK_HOME"]
          llvm_nm = os.path.join(ndk, "toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-nm")
          llvm_ar = os.path.join(ndk, "toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-ar")
          lib_dir = "prebuilt/filament-arm64/lib/arm64-v8a"
          libs = sorted(glob.glob(os.path.join(lib_dir, "*.a")))

          nm_out = subprocess.run(
              [llvm_nm, "--defined-only", "-C", *libs],
              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
          ).stdout

          if "PlatformEGL::Config::Config" in nm_out:
              print("VERIFIED: PlatformEGL symbols present in Filament archives.")
              sys.exit(0)

          print("WARNING: PlatformEGL symbols missing — compiling PlatformEGL.cpp fallback...")
          with open("build-filament-android/compile_commands.json") as f:
              cmds = json.load(f)

          entry = next((c for c in cmds if c["file"].endswith("PlatformEGLAndroid.cpp")), None)
          if not entry:
              print("ERROR: PlatformEGLAndroid.cpp not found in compile_commands.json")
              sys.exit(1)

          src = entry["file"]
          egl_src = os.path.join(os.path.dirname(src), "PlatformEGL.cpp")
          if not os.path.exists(egl_src):
              print(f"ERROR: {egl_src} not found")
              sys.exit(1)

          obj_out = os.path.abspath("build-filament-android/PlatformEGL_fix.cpp.o")
          args = shlex.split(entry["command"])
          new_args = []
          i = 0
          while i < len(args):
              if args[i] == "-o" and i + 1 < len(args):
                  new_args.extend(["-o", obj_out])
                  i += 2
              elif args[i] == src or args[i].endswith("PlatformEGLAndroid.cpp"):
                  new_args.append(egl_src)
                  i += 1
              else:
                  new_args.append(args[i])
                  i += 1

          subprocess.run(new_args, cwd=entry["directory"], check=True)
          subprocess.run([llvm_ar, "rcs", os.path.join(lib_dir, "libbackend.a"), obj_out], check=True)
          print("FIXED: PlatformEGL.cpp compiled and archived into libbackend.a.")
          PYEOF

          ls -lh prebuilt/filament-arm64/lib/arm64-v8a/

      - name: Save Filament Cache
        if: steps.cache-filament.outputs.cache-hit != 'true'
        uses: actions/cache/save@v5
        with:
          path: prebuilt/filament-arm64
          key: filament-arm64-${{ steps.filament_meta.outputs.tag }}-ndk-${{ env.NDK_VERSION }}-gles32-full-v6

      - name: Fetch SDL3 (${{ env.SDL3_VERSION }})
        run: |
          if ! git clone --depth 1 --branch "release-${SDL3_VERSION}" \
            https://github.com/libsdl-org/SDL.git third_party/SDL; then
            echo "Tag release-${SDL3_VERSION} not found, falling back to latest release-3.* tag..."
            LATEST_SDL3=$(git ls-remote --tags --refs https://github.com/libsdl-org/SDL.git "refs/tags/release-3.*" | awk -F/ '{print $NF}' | sort -V | tail -n 1)
            echo "Using SDL3 tag: ${LATEST_SDL3}"
            git clone --depth 1 --branch "${LATEST_SDL3}" https://github.com/libsdl-org/SDL.git third_party/SDL
          fi

      - name: Generate Android Gradle Project
        run: |
          mkdir -p app/src/main/java/com/myengine

          # Copy SDL3 official Android Java glue classes
          cp -r third_party/SDL/android-project/app/src/main/java/org app/src/main/java/

          # settings.gradle.kts
          cat << 'EOF' > settings.gradle.kts
          pluginManagement {
              repositories {
                  google()
                  mavenCentral()
                  gradlePluginPortal()
              }
          }
          dependencyResolutionManagement {
              repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
              repositories {
                  google()
                  mavenCentral()
              }
          }
          rootProject.name = "My3DEngine"
          include(":app")
          EOF

          # Root build.gradle.kts
          cat << EOF > build.gradle.kts
          plugins {
              id("com.android.application") version "${AGP_VERSION}" apply false
          }
          EOF

          # gradle.properties
          cat << 'EOF' > gradle.properties
          org.gradle.jvmargs=-Xmx4g
          android.useAndroidX=true
          EOF

          # app/build.gradle.kts
          cat << EOF > app/build.gradle.kts
          plugins {
              id("com.android.application")
          }

          android {
              namespace = "com.myengine"
              compileSdk = ${COMPILE_SDK}
              buildToolsVersion = "${BUILD_TOOLS}"
              ndkVersion = "${NDK_VERSION}"

              defaultConfig {
                  applicationId = "com.myengine"
                  minSdk = ${MIN_SDK}
                  targetSdk = ${TARGET_SDK}
                  versionCode = 1
                  versionName = "1.0-step1"

                  ndk {
                      abiFilters += "arm64-v8a"
                  }

                  externalNativeBuild {
                      cmake {
                          cppFlags += "-std=c++20"
                          arguments += listOf(
                              "-DANDROID_STL=c++_shared",
                              "-DFILAMENT_PREBUILT_DIR=\${rootDir}/prebuilt/filament-arm64",
                              "-DSDL3_SRC_DIR=\${rootDir}/third_party/SDL"
                          )
                      }
                  }
              }

              externalNativeBuild {
                  cmake {
                      path = file("../CMakeLists.txt")
                      version = "3.31.6"
                  }
              }

              buildTypes {
                  debug {
                      isDebuggable = true
                  }
              }
          }
          EOF

          # AndroidManifest.xml (OpenGL ES 3.2 required)
          cat << 'EOF' > app/src/main/AndroidManifest.xml
          <?xml version="1.0" encoding="utf-8"?>
          <manifest xmlns:android="http://schemas.android.com/apk/res/android">
              <uses-feature android:glEsVersion="0x00030002" android:required="true" />
              <uses-feature android:name="android.hardware.touchscreen" android:required="false" />

              <application
                  android:label="My 3D Engine"
                  android:hardwareAccelerated="true"
                  android:theme="@android:style/Theme.NoTitleBar.Fullscreen">
                  <activity
                      android:name=".MainActivity"
                      android:exported="true"
                      android:alwaysRetainTaskState="true"
                      android:launchMode="singleInstance"
                      android:configChanges="layoutDirection|locale|fontScale|orientation|uiMode|screenLayout|screenSize|smallestScreenSize|keyboard|keyboardHidden|navigation">
                      <intent-filter>
                          <action android:name="android.intent.action.MAIN" />
                          <category android:name="android.intent.category.LAUNCHER" />
                      </intent-filter>
                  </activity>
              </application>
          </manifest>
          EOF

          # MainActivity.java (SDL3 bridge)
          cat << 'EOF' > app/src/main/java/com/myengine/MainActivity.java
          package com.myengine;

          import org.libsdl.app.SDLActivity;

          public class MainActivity extends SDLActivity {
              @Override
              protected String[] getLibraries() {
                  return new String[] { "c++_shared", "SDL3", "main" };
              }
          }
          EOF

      - name: Build Debug APK
        run: gradle assembleDebug --console=plain

      - name: Upload APK
        uses: actions/upload-artifact@v5
        with:
          name: My3DEngine-arm64-APK
          path: app/build/outputs/apk/debug/app-debug.apk
