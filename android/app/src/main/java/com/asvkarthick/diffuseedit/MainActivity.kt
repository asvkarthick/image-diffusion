package com.asvkarthick.diffuseedit

import android.app.Activity
import android.content.ComponentCallbacks2
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.MotionEvent
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioGroup
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import com.asvkarthick.diffuseedit.core.Guidance
import java.util.Random
import kotlin.math.roundToInt

/** The only screen. It shows the state of [EditEngine] and forwards taps to it. */
class MainActivity : Activity() {
    private lateinit var image: ImageView
    private lateinit var hint: TextView
    private lateinit var badge: TextView
    private lateinit var prompt: EditText
    private lateinit var sizes: RadioGroup
    private lateinit var steps: SeekBar
    private lateinit var textGuidance: SeekBar
    private lateinit var imageGuidance: SeekBar
    private lateinit var seed: EditText
    private lateinit var progress: ProgressBar
    private lateinit var status: TextView
    private var tunedFor: Any? = null // bundle whose defaults are in the sliders
    private var comparing = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        avoidSystemBars()
        image = findViewById(R.id.image)
        hint = findViewById(R.id.image_hint)
        badge = findViewById(R.id.badge)
        prompt = findViewById(R.id.prompt)
        sizes = findViewById(R.id.sizes)
        steps = findViewById(R.id.steps)
        textGuidance = findViewById(R.id.text_guidance)
        imageGuidance = findViewById(R.id.image_guidance)
        seed = findViewById(R.id.seed)
        progress = findViewById(R.id.progress)
        status = findViewById(R.id.status)

        click(R.id.import_model) { pickModel() }
        click(R.id.change_model) { pickModel() }
        click(R.id.pick_photo) { pickPhoto() }
        click(R.id.generate) { generate() }
        click(R.id.cancel) { EditEngine.cancel() }
        click(R.id.save) { save() }
        click(R.id.share) { share() }
        click(R.id.reuse) { EditEngine.useResultAsInput() }
        click(R.id.advanced_toggle) {
            val panel = findViewById<View>(R.id.advanced)
            show(panel, panel.visibility != View.VISIBLE)
        }
        click(R.id.new_seed) { seed.setText(Random().nextInt(1_000_000).toString()) }
        val examples = findViewById<LinearLayout>(R.id.examples)
        for (i in 0 until examples.childCount) {
            val b = examples.getChildAt(i) as Button
            b.setOnClickListener { prompt.setText(b.text); prompt.setSelection(b.text.length) }
        }
        // Without a result, a tap picks a photo. With one, holding shows the original.
        image.setOnClickListener { if (EditEngine.after == null && !EditEngine.busy) pickPhoto() }
        image.setOnTouchListener { _, e ->
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> if (EditEngine.after != null) { comparing = true; render() }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> if (comparing) { comparing = false; render() }
            }
            false // let the normal click handling continue
        }
        val sliders = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar?, value: Int, fromUser: Boolean) = renderSliders()
            override fun onStartTrackingTouch(s: SeekBar?) = Unit
            override fun onStopTrackingTouch(s: SeekBar?) = Unit
        }
        for (s in listOf(steps, textGuidance, imageGuidance)) s.setOnSeekBarChangeListener(sliders)
        renderSliders()
    }

    override fun onStart() {
        super.onStart()
        EditEngine.listener = { render() }
        if (EditEngine.bundle == null) EditEngine.findModel(this)
        render()
    }

    override fun onStop() {
        EditEngine.listener = null
        super.onStop()
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) EditEngine.trimMemory()
    }

    // ---- Actions ---------------------------------------------------------

    private fun pickPhoto() {
        val intent = if (Build.VERSION.SDK_INT >= 33) Intent(MediaStore.ACTION_PICK_IMAGES).setType("image/*")
        else Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*")
        startActivityForResult(intent, PICK_PHOTO)
    }

    private fun pickModel() = startActivityForResult(
        Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), PICK_MODEL)

    @Deprecated("Framework API, used to avoid extra libraries")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data
        if (resultCode != RESULT_OK || uri == null) return
        when (requestCode) {
            PICK_PHOTO -> EditEngine.loadPhoto(this, uri)
            PICK_MODEL -> EditEngine.importModel(this, uri)
        }
    }

    private fun generate() {
        val text = prompt.text.toString().trim()
        if (text.isEmpty()) { prompt.error = getString(R.string.prompt_needed); return }
        (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager).hideSoftInputFromWindow(prompt.windowToken, 0)
        val s = seed.text.toString().toLongOrNull() ?: Random().nextInt(1_000_000).toLong()
        seed.setText(s.toString())
        EditEngine.edit(text, baseSize(), stepCount(), textValue(), imageValue(), s)
    }

    private fun save(): Uri? {
        val result = EditEngine.after ?: return null
        EditEngine.savedUri?.let { return it }
        return try {
            ImageIo.save(this, result).also {
                EditEngine.savedUri = it
                Toast.makeText(this, R.string.saved, Toast.LENGTH_SHORT).show()
            }
        } catch (e: Exception) {
            Toast.makeText(this, getString(R.string.save_failed, e.message), Toast.LENGTH_LONG).show()
            null
        }
    }

    private fun share() {
        val uri = save() ?: return
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("image/png")
            .putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null))
    }

    // ---- Slider values ---------------------------------------------------

    private fun baseSize() = when (sizes.checkedRadioButtonId) {
        R.id.size_fast -> 256
        R.id.size_detail -> 512
        else -> 384
    }

    private fun stepCount() = steps.progress + 1
    private fun textValue() = 1f + textGuidance.progress / 2f       // 1.0, 1.5, 2.0 ...
    private fun imageValue() = 1f + imageGuidance.progress / 10f    // 1.0, 1.1 ... 2.5

    private fun renderSliders() {
        val runs = stepCount() * Guidance.terms(textValue(), imageValue()).size
        findViewById<TextView>(R.id.steps_label).text = getString(R.string.steps_value, stepCount(), runs)
        findViewById<TextView>(R.id.text_guidance_label).text = getString(R.string.text_guidance_value, textValue())
        findViewById<TextView>(R.id.image_guidance_label).text = getString(R.string.image_guidance_value, imageValue())
    }

    // ---- Rendering -------------------------------------------------------

    private fun render() {
        val e = EditEngine
        val model = e.bundle
        if (model != null && tunedFor !== model) {
            tunedFor = model
            steps.max = model.maxSteps - 1
            steps.progress = model.defaultSteps - 1
            textGuidance.max = ((model.maxTextGuidance - 1) * 2).roundToInt()
            textGuidance.progress = ((model.defaultTextGuidance - 1) * 2).roundToInt()
            imageGuidance.progress = ((model.defaultImageGuidance - 1) * 10).roundToInt()
            renderSliders()
        }
        val hasResult = e.after != null
        val shown = if (hasResult) (if (comparing) e.before else e.after) else e.source
        image.setImageBitmap(shown)
        show(hint, shown == null)
        show(badge, hasResult)
        badge.setText(if (comparing) R.string.badge_before else R.string.badge_after)

        show(R.id.model_card, model == null && e.modelChecked)
        findViewById<Button>(R.id.import_model).isEnabled = !e.busy
        findViewById<Button>(R.id.change_model).isEnabled = !e.busy
        findViewById<Button>(R.id.pick_photo).isEnabled = !e.busy
        findViewById<Button>(R.id.generate).isEnabled = !e.busy && model != null && e.source != null
        show(R.id.generate, !e.busy)
        show(R.id.cancel, e.busy)
        show(R.id.result_row, hasResult && !e.busy)
        show(progress, e.busy)
        progress.isIndeterminate = e.percent < 0
        if (e.percent >= 0) progress.progress = e.percent
        val message = e.error ?: e.status
        status.text = message
        show(status, message.isNotEmpty())
        status.setTextColor(getColor(if (e.error != null) R.color.error else R.color.text_secondary))
        findViewById<TextView>(R.id.about).text =
            getString(R.string.about, BuildConfig.VERSION_NAME, model?.source ?: getString(R.string.no_model))
        // A sleeping phone slows the CPU down, so keep the screen on while working
        if (e.busy) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun click(id: Int, action: () -> Unit) = findViewById<View>(id).setOnClickListener { action() }
    private fun show(id: Int, visible: Boolean) = show(findViewById<View>(id), visible)
    private fun show(v: View, visible: Boolean) { v.visibility = if (visible) View.VISIBLE else View.GONE }

    /** Android 15+ draws apps behind the status bar, navigation bar and keyboard. */
    private fun avoidSystemBars() {
        val root = findViewById<View>(R.id.root)
        if (Build.VERSION.SDK_INT < 30) { root.fitsSystemWindows = true; return }
        window.setDecorFitsSystemWindows(false)
        root.setOnApplyWindowInsetsListener { v, insets ->
            val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or
                WindowInsets.Type.ime())
            v.setPadding(i.left, i.top, i.right, i.bottom)
            WindowInsets.CONSUMED
        }
    }

    private companion object {
        const val PICK_PHOTO = 1
        const val PICK_MODEL = 2
    }
}
