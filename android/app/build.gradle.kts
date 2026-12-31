plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.asvkarthick.diffuseedit"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.asvkarthick.diffuseedit"
        minSdk = 29
        targetSdk = 35
        versionCode = 2
        versionName = "1.0.1"
        // The Pixel 8 only runs 64-bit code
        ndk { abiFilters += "arm64-v8a" }
    }

    buildFeatures { buildConfig = true }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    // The only library in the app. Same version as in tools/requirements.txt.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.27.0")
}
