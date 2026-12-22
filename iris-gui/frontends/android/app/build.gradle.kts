import org.gradle.process.ExecOperations
import javax.inject.Inject

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

// What the release scripts say (scripts/dist/package-android.sh); a build by hand is
// version 1, which Play would refuse.
val versionFromEnv: String? = System.getenv("IRIS_ANDROID_VERSION_NAME")
val codeFromEnv: Int? = System.getenv("IRIS_ANDROID_VERSION_CODE")?.toInt()
val keystore: String? = System.getenv("IRIS_ANDROID_KEYSTORE")

android {
    namespace = "io.github.danifunker.iris"
    compileSdk = 37
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "io.github.danifunker.iris"
        // Android 11: the oldest on tablets worth running this on, and on
        // every Chromebook that still gets updates.
        minSdk = 30
        targetSdk = 37
        versionCode = codeFromEnv ?: 1
        versionName = versionFromEnv ?: "dev"
        // A library with parts for 32-bit processors must not make Play offer
        // the app there.
        ndk { abiFilters += setOf("arm64-v8a", "x86_64") }
    }

    signingConfigs {
        if (keystore != null) {
            create("release") {
                storeFile = file(keystore)
                storePassword = System.getenv("IRIS_ANDROID_KEYSTORE_PASSWORD")
                keyAlias = "upload"
                // A PKCS12 keystore, which is what keytool makes, has one password.
                keyPassword = storePassword
            }
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.findByName("release")
            // Play shows native crashes by name with these.
            ndk { debugSymbolLevel = "SYMBOL_TABLE" }
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging {
        // Left as they are in the package and mapped from it, 16 KB aligned.
        jniLibs { useLegacyPackaging = false }
    }
    // One download with every language: IRIS has its own language setting.
    bundle { language { enableSplit = false } }
    lint {
        abortOnError = true
        // New versions of libraries are no error of this build's.
        disable += setOf("GradleDependency", "AndroidGradlePluginVersion", "NewerVersionAvailable")
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.09.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.core:core-ktx:1.18.0")
}

/** The native half (iris-gui/frontends/android/src), built by cargo-ndk. */
abstract class CargoNdk @Inject constructor(private val run: ExecOperations) : DefaultTask() {
    @get:Input abstract val abis: ListProperty<String>
    @get:Input abstract val profile: Property<String>
    @get:Input abstract val ndk: Property<String>
    @get:Internal abstract val crate: DirectoryProperty
    @get:OutputDirectory abstract val out: DirectoryProperty

    @TaskAction
    fun build() {
        // The disc image library is C++, and Android has no C++ runtime to share.
        val args = mutableListOf("cargo", "ndk", "-P", "30", "--link-libcxx-shared", "-o", out.get().asFile.path)
        abis.get().forEach { args += listOf("-t", it) }
        args += listOf("build", "--profile", profile.get(), "--locked", "-p", "iris-gui-android", "--features", "lightning,jitv2")
        run.exec {
            workingDir = crate.get().asFile
            environment("ANDROID_NDK_HOME", ndk.get())
            commandLine = args
        }.assertNormalExitValue()
    }
}

androidComponents {
    onVariants { variant ->
        val name = variant.name.replaceFirstChar { it.uppercase() }
        // `-Pabis=x86_64` for one kind of device; Play gets both.
        val abis = providers.gradleProperty("abis").map { it.split(",") }.orElse(listOf("arm64-v8a", "x86_64"))
        // Always optimised: an emulator built without is no use even to try.
        // `-PcargoProfile=dev` for a quick link.
        val task = tasks.register<CargoNdk>("cargoNdk$name") {
            this.abis = abis
            profile = providers.gradleProperty("cargoProfile").orElse("release")
            ndk = sdkComponents.ndkDirectory.map { it.asFile.path }
            crate = layout.projectDirectory.dir("..")
            // Cargo knows best whether anything changed.
            outputs.upToDateWhen { false }
        }
        variant.sources.jniLibs?.addGeneratedSourceDirectory(task, CargoNdk::out)
    }
}
