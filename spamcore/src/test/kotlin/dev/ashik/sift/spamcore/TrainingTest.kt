package dev.ashik.sift.spamcore

import dev.ashik.sift.spamcore.features.Features
import dev.ashik.sift.spamcore.features.SparseVector
import dev.ashik.sift.spamcore.head.HeadCodec
import dev.ashik.sift.spamcore.head.LinearHead
import dev.ashik.sift.spamcore.train.ExampleWeighting
import dev.ashik.sift.spamcore.train.MapLogisticTrainer
import dev.ashik.sift.spamcore.train.PreparedExample
import dev.ashik.sift.spamcore.train.Priors
import dev.ashik.sift.spamcore.train.Targets
import dev.ashik.sift.spamcore.train.Weighting
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.random.Random

class TrainingTest {
    private val fixture: JsonObject by lazy {
        Json.parseToJsonElement(javaClass.classLoader.getResource("golden/trainer_v1.json")!!.readText()).jsonObject
    }

    private fun JsonArray.floats() = FloatArray(size) { this[it].jsonPrimitive.double.toFloat() }
    private fun JsonArray.doubles() = DoubleArray(size) { this[it].jsonPrimitive.double }
    private fun JsonArray.ints() = IntArray(size) { this[it].jsonPrimitive.int }

    private fun baseHead(): LinearHead {
        val b = fixture["base"]!!.jsonObject
        fun sparseBlock(idxName: String, valName: String) = FloatArray(Features.BUCKETS).also { w ->
            val vals = b[valName]!!.jsonArray.floats()
            b[idxName]!!.jsonArray.ints().forEachIndexed { i, k -> w[k] = vals[i] }
        }
        return LinearHead(
            bias = b["bias"]!!.jsonPrimitive.double,
            wEmbed = b["w_embed"]!!.jsonArray.floats(),
            muEmbed = b["mu_embed"]!!.jsonArray.floats(),
            wMeta = b["w_meta"]!!.jsonArray.floats(),
            muMeta = b["mu_meta"]!!.jsonArray.floats(),
            wHash = sparseBlock("hash_idx", "hash_val"),
            wSnd = sparseBlock("snd_idx", "snd_val"),
            idf = FloatArray(Features.BUCKETS) { 1f },
            fbBias = 0.0, fbScale = 1.0, wMetaFb = FloatArray(Features.N_META),
        )
    }

    private fun examples(): List<PreparedExample> = fixture["examples"]!!.jsonArray.map { el ->
        val o = el.jsonObject
        PreparedExample(
            key = o["key"]!!.jsonPrimitive.long,
            label = o["label"]!!.jsonPrimitive.int,
            createdAt = o["created_at"]!!.jsonPrimitive.long,
            embedding = (o["emb"] as? JsonArray)?.floats().takeIf { o["emb"] !is JsonNull },
            meta = o["meta"]!!.jsonArray.floats(),
            sparse = SparseVector(o["idx"]!!.jsonArray.ints(), o["val"]!!.jsonArray.floats()),
            snd = SparseVector(o["snd_idx"]!!.jsonArray.ints(), o["snd_val"]!!.jsonArray.floats()),
            sid = o["sid"]!!.jsonPrimitive.contentOrNull,
        )
    }

    private fun weighting() = fixture["weighting"]!!.jsonObject.let {
        Weighting(
            spam = it["spam"]!!.jsonPrimitive.double, ham = it["ham"]!!.jsonPrimitive.double,
            clusterCap = it["cluster_cap"]!!.jsonPrimitive.double, clusterCos = it["cluster_cos"]!!.jsonPrimitive.double,
        )
    }

    private fun priors() = fixture["priors"]!!.jsonObject.let {
        Priors(
            it["embed"]!!.jsonPrimitive.double, it["meta"]!!.jsonPrimitive.double, it["hash"]!!.jsonPrimitive.double,
            it["snd"]!!.jsonPrimitive.double, it["sender"]!!.jsonPrimitive.double,
        )
    }

    private fun cap() = fixture["sender_cap"]!!.jsonPrimitive.double

    private fun targets() = fixture["targets"]!!.jsonObject.let {
        Targets(spam = it["spam"]!!.jsonPrimitive.double, ham = it["ham"]!!.jsonPrimitive.double)
    }

    @Test
    fun `example weights match python`() {
        val expected = fixture["expected"]!!.jsonObject["weights"]!!.jsonArray.doubles()
        assertArrayEquals(expected, ExampleWeighting.weights(examples(), weighting()), 1e-12)
    }

    @Test
    fun `base logits with the sender term match python`() {
        val expected = fixture["expected"]!!.jsonObject["z"]!!.jsonArray.doubles()
        val head = baseHead()
        val ex = examples()
        assertTrue(ex.count { it.snd.size > 0 } > 40 && ex.any { it.snd.size == 0 })
        val worst = ex.indices.maxOf { abs(head.z(ex[it].embedding, ex[it].meta, ex[it].sparse, ex[it].snd, ex[it].sid) - expected[it]) }
        assertTrue(worst < 1e-9, "max |z_kotlin - z_python| = $worst")
    }

    @Test
    fun `trainer reaches the same optimum as scipy`() {
        val exp = fixture["expected"]!!.jsonObject
        val ex = examples()
        val weights = ExampleWeighting.weights(ex, weighting())
        val result = MapLogisticTrainer().train(baseHead(), ex, weights, priors(), targets(), cap())
        assertTrue(result.gradNorm < 1e-6, "gradient at optimum ${result.gradNorm} after ${result.iterations} iterations")
        val worst = maxOf(
            maxDiff(exp["w_embed"]!!.jsonArray.floats(), result.head.wEmbed),
            maxDiff(exp["w_meta"]!!.jsonArray.floats(), result.head.wMeta),
            exp["active_idx"]!!.jsonArray.ints().let { idx ->
                maxDiff(exp["active_val"]!!.jsonArray.floats(), FloatArray(idx.size) { result.head.wHash[idx[it]] })
            },
            exp["snd_active_idx"]!!.jsonArray.ints().let { idx ->
                maxDiff(exp["snd_active_val"]!!.jsonArray.floats(), FloatArray(idx.size) { result.head.wSnd[idx[it]] })
            },
        )
        assertTrue(worst < 1e-4, "max |w_kotlin - w_python| = $worst")
        // The sender weights, with some at each end of the cap.
        val ids = exp["sender_ids"]!!.jsonArray.map { it.jsonPrimitive.content }
        assertEquals(ids.toSet(), result.head.wSender.keys)
        val senderDiff = maxDiff(exp["sender_val"]!!.jsonArray.floats(), FloatArray(ids.size) { result.head.wSender.getValue(ids[it]) })
        assertTrue(senderDiff < 1e-4, "max |w_sender kotlin - python| = $senderDiff")
        val cap = cap().toFloat()
        assertTrue(result.head.wSender.values.any { it == cap } && result.head.wSender.values.any { it == -cap })
    }

    @Test
    fun `sender-type weights never move`() {
        val base = baseHead()
        val ex = examples()
        val r = MapLogisticTrainer().train(base, ex, ExampleWeighting.weights(ex, weighting()), priors(), targets(), cap())
        for (j in Features.SENDER_RANGE) assertEquals(base.wMeta[j], r.head.wMeta[j], "sender weight ${Features.META_NAMES[j]}")
    }

    @Test
    fun `no examples returns the base head and frozen priors pin every block`() {
        val base = baseHead()
        assertTrue(MapLogisticTrainer().train(base, emptyList(), DoubleArray(0), Priors(), targets(), cap()).head === base)
        val ex = examples()
        val frozen = Priors(Priors.FROZEN, Priors.FROZEN, Priors.FROZEN, Priors.FROZEN, Priors.FROZEN)
        val r = MapLogisticTrainer().train(base, ex, ExampleWeighting.weights(ex, weighting()), frozen, targets(), cap()).head
        assertArrayEquals(base.wEmbed, r.wEmbed)
        assertArrayEquals(base.wMeta, r.wMeta)
        assertArrayEquals(base.wHash, r.wHash)
        assertArrayEquals(base.wSnd, r.wSnd)
        assertTrue(r.wSender.isEmpty())
    }

    @Test
    fun `the sender block learns only from examples with a sender and a frozen prior pins it`() {
        val base = baseHead()
        val ex = examples()
        val w = ExampleWeighting.weights(ex, weighting())
        val learned = MapLogisticTrainer().train(base, ex, w, priors(), targets(), cap()).head
        val sndActive = ex.flatMap { it.snd.indices.asIterable() }.toSet()
        val moved = (0 until Features.BUCKETS).filter { learned.wSnd[it] != base.wSnd[it] }
        assertTrue(moved.isNotEmpty() && sndActive.containsAll(moved), "moved ${moved.size} SND weights")
        val withoutSenders = ex.filter { it.snd.size == 0 }
        val none = MapLogisticTrainer().train(base, withoutSenders, DoubleArray(withoutSenders.size) { 1.0 }, priors(), targets(), cap()).head
        assertTrue(none.wSnd === base.wSnd)
        val pinned = MapLogisticTrainer().train(base, ex, w, priors().copy(snd = Priors.FROZEN), targets(), cap()).head
        assertArrayEquals(base.wSnd, pinned.wSnd)
        assertTrue((0 until Features.BUCKETS).any { pinned.wHash[it] != base.wHash[it] })
    }

    @Test
    fun `training is deterministic and raises the score of the labeled examples`() {
        val base = baseHead()
        val ex = examples()
        val w = ExampleWeighting.weights(ex, weighting())
        val a = MapLogisticTrainer().train(base, ex, w, priors(), targets(), cap()).head
        val b = MapLogisticTrainer().train(base, ex, w, priors(), targets(), cap()).head
        assertArrayEquals(a.wEmbed, b.wEmbed)
        assertArrayEquals(a.wHash, b.wHash)
        // On average the personalized model agrees more with the labels than the base model does.
        fun agreement(h: LinearHead) = ex.sumOf { e ->
            val p = LinearHead.sigmoid(h.z(e.embedding, e.meta, e.sparse, e.snd, e.sid))
            if (e.label == 1) p else 1 - p
        }
        assertTrue(agreement(a) > agreement(base))
    }

    @Test
    fun `a spam mark is trained past its cutoff`() {
        // The base model already scores this message at p ≈ 0.95. Plain logistic loss (target 0) leaves it below a
        // cutoff of 4; trained against that cutoff, the same mark carries it past.
        val base = LinearHead(
            bias = 3.0, wEmbed = FloatArray(LinearHead.EMBED_DIM), muEmbed = FloatArray(LinearHead.EMBED_DIM),
            wMeta = FloatArray(Features.N_META), muMeta = FloatArray(Features.N_META), wHash = FloatArray(Features.BUCKETS),
            wSnd = FloatArray(Features.BUCKETS), idf = FloatArray(Features.BUCKETS) { 1f }, fbBias = 0.0, fbScale = 1.0,
            wMetaFb = FloatArray(Features.N_META),
        )
        val bucket = SparseVector(intArrayOf(42), floatArrayOf(1f))
        val spam = PreparedExample(1, 1, 0, null, FloatArray(Features.N_META), bucket, bucket)
        val priors = Priors(embed = Priors.FROZEN, meta = Priors.FROZEN, hash = 0.5, snd = 0.5)
        fun z(targets: Targets) = MapLogisticTrainer().train(base, listOf(spam), doubleArrayOf(1.0), priors, targets, 1.5).head
            .z(null, spam.meta, spam.sparse, spam.snd, null)
        val plain = z(Targets(spam = 0.0, ham = 0.0))
        val cutoff = z(Targets(spam = 4.0, ham = 0.0))
        assertTrue(plain < 4.0 && cutoff > 4.0, "z with target 0: $plain, with target 4: $cutoff")
    }

    private fun neutralHead(bias: Double) = LinearHead(
        bias = bias, wEmbed = FloatArray(LinearHead.EMBED_DIM), muEmbed = FloatArray(LinearHead.EMBED_DIM),
        wMeta = FloatArray(Features.N_META), muMeta = FloatArray(Features.N_META), wHash = FloatArray(Features.BUCKETS),
        wSnd = FloatArray(Features.BUCKETS), idf = FloatArray(Features.BUCKETS) { 1f }, fbBias = 0.0, fbScale = 1.0,
        wMetaFb = FloatArray(Features.N_META),
    )

    /** A mark with one n-gram of its own and no sender × content pairs. */
    private fun mark(key: Long, label: Int, sid: String?) = PreparedExample(
        key, label, key, null, FloatArray(Features.N_META), SparseVector(intArrayOf(100 + key.toInt()), floatArrayOf(1f)),
        SparseVector.EMPTY, sid,
    )

    @Test
    fun `a sender's weight stops at the cap however many spam marks it has`() {
        val priors = Priors(embed = Priors.FROZEN, meta = Priors.FROZEN, hash = 1.0, snd = 0.25, sender = 0.1)
        val marks = (0L until 30L).map { mark(it, 1, "PROMOX") }
        val r = MapLogisticTrainer().train(neutralHead(-3.0), marks, DoubleArray(marks.size) { 1.0 }, priors, Targets(4.0, 0.0), 1.5)
        assertEquals(1.5f, r.head.wSender.getValue("PROMOX"))
        assertTrue(r.gradNorm < 1e-6, "gradient at optimum ${r.gradNorm}")
        // The wording takes what the capped sender can't: every mark's own n-gram still moves toward spam.
        assertTrue(marks.all { r.head.wHash[it.sparse.indices[0]] > 0f })
        val free = MapLogisticTrainer().train(neutralHead(-3.0), marks, DoubleArray(marks.size) { 1.0 }, priors, Targets(4.0, 0.0), 100.0)
        assertTrue(free.head.wSender.getValue("PROMOX") > 2f, "uncapped: ${free.head.wSender}")
    }

    @Test
    fun `each sender learns one weight from its own marks, in both directions`() {
        val priors = Priors(embed = Priors.FROZEN, meta = Priors.FROZEN, hash = 1.0, snd = 0.25, sender = 8.0)
        fun train(marks: List<PreparedExample>) =
            MapLogisticTrainer().train(neutralHead(0.0), marks, DoubleArray(marks.size) { 1.0 }, priors, Targets(4.0, 0.0), 1.5).head
        val marks = listOf(mark(1, 1, "PROMOX"), mark(2, 1, "PROMOX"), mark(3, 0, "BANKX"), mark(4, 1, null))
        val head = train(marks)
        assertEquals(setOf("PROMOX", "BANKX"), head.wSender.keys) // a mark without a sender adds none
        assertTrue(head.wSender.getValue("PROMOX") in 0f..1.5f && head.wSender.getValue("BANKX") in -1.5f..0f, "${head.wSender}")
        // A not-spam mark on another of its messages pulls the sender's weight back.
        assertTrue(train(marks + mark(5, 0, "PROMOX")).wSender.getValue("PROMOX") < head.wSender.getValue("PROMOX"))
        // A frozen sender prior learns no sender weights.
        val none = MapLogisticTrainer().train(neutralHead(0.0), marks, DoubleArray(marks.size) { 1.0 },
            priors.copy(sender = Priors.FROZEN), Targets(4.0, 0.0), 1.5).head
        assertTrue(none.wSender.isEmpty())
    }

    @Test
    fun `five thousand examples train in under a second`() {
        // Realistic structure: messages come from campaigns (shared n-grams + noise, one sender each) whose label is
        // consistent.
        val base = baseHead()
        val rnd = Random(3)
        class Campaign(val grams: List<Int>, val sender: List<Int>, val center: FloatArray, val spam: Boolean)
        val campaigns = (0 until 60).map { c ->
            Campaign(
                (0 until 150).map { rnd.nextInt(Features.BUCKETS) }, (0 until 60).map { rnd.nextInt(Features.BUCKETS) },
                FloatArray(LinearHead.EMBED_DIM) { rnd.nextFloat() - 0.5f }, c % 3 == 0,
            )
        }
        fun sparse(idx: List<Int>): SparseVector {
            val sorted = idx.distinct().sorted().toIntArray()
            return SparseVector(sorted, FloatArray(sorted.size) { 0.1f + rnd.nextFloat() * 0.1f })
        }
        val ex = (0 until 5000).map { i ->
            val c = campaigns[rnd.nextInt(campaigns.size)]
            val grams = sparse(c.grams.filter { rnd.nextFloat() < 0.8f } + (0 until 20).map { rnd.nextInt(Features.BUCKETS) })
            val snd = sparse(c.sender.filter { rnd.nextFloat() < 0.8f })
            val emb = FloatArray(LinearHead.EMBED_DIM) { c.center[it] + (rnd.nextFloat() - 0.5f) * 0.2f }
            PreparedExample(i.toLong(), if (c.spam) 1 else 0, i.toLong(), emb, FloatArray(Features.N_META) { rnd.nextFloat() }, grams, snd,
                sid = "S${campaigns.indexOf(c)}")
        }
        val w = DoubleArray(ex.size) { 1.0 }
        MapLogisticTrainer(maxIterations = 5).train(base, ex.take(200), w, Priors(), targets(), cap()) // JIT warm-up
        val t0 = System.nanoTime()
        // A cap some campaigns' senders reach, so the timing includes the active set's extra rounds.
        val r = MapLogisticTrainer().train(base, ex, w, Priors(), targets(), 0.3)
        val ms = (System.nanoTime() - t0) / 1e6
        assertTrue(ms < 1000, "took $ms ms (${r.iterations} iterations)")
        assertTrue(r.head.wSender.values.any { abs(it) == 0.3f }, "no sender reached the cap: ${r.head.wSender}")
    }

    @Test
    fun `codec round trips and rejects corruption`() {
        val head = baseHead()
        val bytes = HeadCodec.encode(head.toBlocks())
        val back = LinearHead.fromBlocks(HeadCodec.decode(bytes))
        assertEquals(head.bias, back.bias)
        assertArrayEquals(head.wHash, back.wHash)
        assertArrayEquals(head.wSnd, back.wSnd)
        assertArrayEquals(head.muMeta, back.muMeta)
        bytes[100] = (bytes[100] + 1).toByte()
        assertThrows(HeadCodec.FormatException::class.java) { HeadCodec.decode(bytes) }
    }

    private fun maxDiff(a: FloatArray, b: FloatArray): Double {
        assertEquals(a.size, b.size)
        return a.indices.maxOf { abs(a[it].toDouble() - b[it]) }
    }
}
