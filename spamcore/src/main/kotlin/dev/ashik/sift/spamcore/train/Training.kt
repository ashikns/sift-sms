package dev.ashik.sift.spamcore.train

import dev.ashik.sift.spamcore.combine.Thresholds
import dev.ashik.sift.spamcore.features.Features
import dev.ashik.sift.spamcore.features.SparseVector
import dev.ashik.sift.spamcore.head.LinearHead
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sign
import kotlin.math.sqrt

/** A marked message with its features computed, ready for training. Label: 1 = spam, 0 = ham. */
class PreparedExample(
    val key: Long,
    val label: Int,
    val createdAt: Long,
    val embedding: FloatArray?,
    val meta: FloatArray,
    val sparse: SparseVector,
    /** The sender × content (SND) vector; empty without a sender identity. */
    val snd: SparseVector,
    /** The sender's identity (ml/SPEC.md sid): its learned weight, and the memory's "not spam" rule. */
    val sid: String? = null,
    val domains: Set<String> = emptySet(),
)

/**
 * The logit each mark is trained against (mirrors ml/src/smsml/head.py Targets): the Balanced Spam cutoff's for spam,
 * the Possible-spam cutoff's for not spam.
 */
data class Targets(val spam: Double, val ham: Double) {
    companion object {
        fun of(thresholds: Thresholds) = Targets(spam = LinearHead.logit(thresholds.balanced), ham = LinearHead.logit(thresholds.warn))
    }
}

/**
 * Prior strengths per weight block. A block whose prior is ≥ [FROZEN] is pinned at its base weights ([sender]: no
 * sender learns a weight).
 */
data class Priors(
    val embed: Double = 1.0,
    val meta: Double = 4.0,
    val hash: Double = 0.5,
    val snd: Double = 0.5,
    val sender: Double = 1.0,
) {
    companion object {
        const val FROZEN = 1e5
    }
}

data class Weighting(
    val spam: Double = 1.0,
    val ham: Double = 1.0,
    val clusterCap: Double = 2.0,
    val clusterCos: Double = 0.8,
)

/** Mirrors ml/src/smsml/head.py example_weights: base weights over all marks, leader-clustered caps. */
object ExampleWeighting {
    fun weights(examples: List<PreparedExample>, w: Weighting): DoubleArray {
        val n = examples.size
        val base = DoubleArray(n) { i -> if (examples[i].label == 1) w.spam else w.ham }
        val leaders = ArrayList<Int>()
        val clusterOf = IntArray(n) { -1 }
        for (i in 0 until n) {
            val e = examples[i]
            var joined = -1
            for ((c, lead) in leaders.withIndex()) {
                val le = examples[lead]
                if (le.label == e.label && SparseVector.cosine(le.sparse, e.sparse) >= w.clusterCos) {
                    joined = c
                    break
                }
            }
            if (joined == -1) {
                clusterOf[i] = leaders.size
                leaders.add(i)
            } else {
                clusterOf[i] = joined
            }
        }
        val totals = DoubleArray(leaders.size)
        for (i in 0 until n) totals[clusterOf[i]] += base[i]
        val out = base.copyOf()
        for (i in 0 until n) {
            if (totals[clusterOf[i]] > w.clusterCap) out[i] = base[i] * (w.clusterCap / totals[clusterOf[i]])
        }
        return out
    }
}

/**
 * MAP logistic regression anchored to the base head (see ml/src/smsml/head.py personalize):
 *   minimize Σ cᵢ·logloss(zᵢ − tᵢ, yᵢ) + ½ Σ_g λ_g ‖w_g − w_base,g‖²   subject to |w_sender| ≤ senderCap
 * over the embedding block, the content metadata, the active hashed n-gram weights, the active sender × content
 * (SND) weights and one weight per sender identity among the examples, where tᵢ is the mark's [Targets] logit, so a
 * spam mark pushes its message toward a clear Spam score. The bias and the sender-type features stay frozen at the
 * base weights (a mark on one short-code promo must not shift every short-code message). A sender's own weight starts
 * at 0, moves only with that sender's marks, and takes only what their wording doesn't explain; the cap keeps it to a
 * nudge, because one sender can send both promos and messages the user needs. Solved with L-BFGS (memory 7) and Armijo
 * backtracking, in double precision and deterministic order, inside an active set for the cap.
 */
class MapLogisticTrainer(
    private val memory: Int = 7,
    private val maxIterations: Int = 150,
    private val gradTolerance: Double = 1e-6,
) {
    data class Result(val head: LinearHead, val iterations: Int, val objective: Double, val gradNorm: Double)

    fun train(
        base: LinearHead,
        examples: List<PreparedExample>,
        weights: DoubleArray,
        priors: Priors,
        targets: Targets,
        senderCap: Double,
        cancelled: () -> Boolean = { false },
    ): Result {
        val use = examples.indices.filter { weights[it] > 0.0 }
        if (use.isEmpty()) return Result(base, 0, 0.0, 0.0)
        val active = use.flatMap { examples[it].sparse.indices.asIterable() }.toSortedSet().toIntArray()
        val sndActive = use.flatMap { examples[it].snd.indices.asIterable() }.toSortedSet().toIntArray()
        val senders = if (priors.sender >= Priors.FROZEN) emptyList() else use.mapNotNull { examples[it].sid }.toSortedSet().toList()
        val pos = HashMap<Int, Int>(active.size * 2).apply { active.forEachIndexed { j, k -> put(k, j) } }
        val sndPos = HashMap<Int, Int>(sndActive.size * 2).apply { sndActive.forEachIndexed { j, k -> put(k, j) } }
        val senderPos = HashMap<String, Int>(senders.size * 2).apply { senders.forEachIndexed { j, sid -> put(sid, j) } }
        val de = LinearHead.EMBED_DIM
        val dm = Features.N_META
        val hOff = de + dm
        val sOff = hOff + active.size
        val bOff = sOff + sndActive.size
        val d = bOff + senders.size
        val theta0 = DoubleArray(d)
        for (i in 0 until de) theta0[i] = base.wEmbed[i].toDouble()
        for (j in 0 until dm) theta0[de + j] = base.wMeta[j].toDouble()
        for ((j, k) in active.withIndex()) theta0[hOff + j] = base.wHash[k].toDouble()
        for ((j, k) in sndActive.withIndex()) theta0[sOff + j] = base.wSnd[k].toDouble()
        for ((j, sid) in senders.withIndex()) theta0[bOff + j] = base.senderTerm(sid)
        val lambda = DoubleArray(d) { i ->
            when {
                i < de -> priors.embed
                i < hOff -> priors.meta
                i < sOff -> priors.hash
                i < bOff -> priors.snd
                else -> priors.sender
            }
        }
        // Frozen coordinates get a zero gradient, so L-BFGS never moves them off the base weights: always the
        // sender-type features, plus any block whose prior is at least Priors.FROZEN (a frozen sender prior has no
        // coordinates at all).
        val frozen = BooleanArray(d) { i ->
            when {
                i < de -> priors.embed >= Priors.FROZEN
                i < hOff -> (i - de) in Features.SENDER_RANGE || priors.meta >= Priors.FROZEN
                i < sOff -> priors.hash >= Priors.FROZEN
                i < bOff -> priors.snd >= Priors.FROZEN
                else -> false
            }
        }
        val rows = use.map { i ->
            val e = examples[i]
            val emb = e.embedding?.let { em -> DoubleArray(de) { em[it].toDouble() - base.muEmbed[it] } }
            val meta = DoubleArray(dm) { e.meta[it].toDouble() - base.muMeta[it] }
            val hp = IntArray(e.sparse.size) { pos.getValue(e.sparse.indices[it]) }
            val hv = DoubleArray(e.sparse.size) { e.sparse.values[it].toDouble() }
            val sp = IntArray(e.snd.size) { sndPos.getValue(e.snd.indices[it]) }
            val sv = DoubleArray(e.snd.size) { e.snd.values[it].toDouble() }
            val b = e.sid?.let { senderPos[it] } ?: -1
            Row(emb, meta, hp, hv, sp, sv, b, e.label.toDouble(), weights[i], if (e.label == 1) targets.spam else targets.ham)
        }
        val problem = Problem(base.bias, rows, theta0, lambda, frozen, de, dm, sOff, bOff)

        val theta = theta0.copyOf()
        val g = DoubleArray(d)
        var iterations = 0
        var f = 0.0
        // The cap, by an active set: solve with the pinned sender weights held at their bound, pin every weight past the
        // cap at the cap, release a pinned weight whose gradient points back inside, and repeat. The problem is strictly
        // convex, so this ends at the constrained optimum that scipy's L-BFGS-B finds for the Python reference.
        for (round in 0 until MAX_ROUNDS) {
            val (n, objective) = minimize(problem, theta, g, cancelled)
            iterations += n
            f = objective
            if (cancelled()) break
            var changed = false
            for (j in senders.indices) {
                val i = bOff + j
                if (!problem.fixed[i] && abs(theta[i]) > senderCap) {
                    theta[i] = senderCap * sign(theta[i])
                    problem.fixed[i] = true
                    changed = true
                }
            }
            if (!changed) {
                val raw = DoubleArray(d)
                problem.eval(theta, raw, masked = false)
                for (j in senders.indices) {
                    val i = bOff + j
                    if (problem.fixed[i] && raw[i] * sign(theta[i]) > gradTolerance) {
                        problem.fixed[i] = false
                        changed = true
                    }
                }
            }
            if (!changed) break
        }
        val wEmbed = FloatArray(de) { theta[it].toFloat() }
        val wMeta = FloatArray(dm) { theta[de + it].toFloat() }
        val wHash = base.wHash.copyOf()
        for ((j, k) in active.withIndex()) wHash[k] = theta[hOff + j].toFloat()
        val wSnd = if (sndActive.isEmpty()) base.wSnd else base.wSnd.copyOf()
        for ((j, k) in sndActive.withIndex()) wSnd[k] = theta[sOff + j].toFloat()
        val wSender = if (senders.isEmpty()) base.wSender else HashMap(base.wSender).apply {
            for ((j, sid) in senders.withIndex()) put(sid, theta[bOff + j].toFloat())
        }
        val head = base.copyWith(wEmbed = wEmbed, wMeta = wMeta, wHash = wHash, wSnd = wSnd, wSender = wSender)
        return Result(head, iterations, f, infNorm(g))
    }

    /**
     * L-BFGS from [theta] over the problem's free coordinates, updating [theta] and its gradient [g] in place.
     * Returns the iterations taken and the objective reached.
     */
    private fun minimize(problem: Problem, theta: DoubleArray, g: DoubleArray, cancelled: () -> Boolean): Pair<Int, Double> {
        val d = theta.size
        var f = problem.eval(theta, g)
        val sList = ArrayDeque<DoubleArray>()
        val yList = ArrayDeque<DoubleArray>()
        val rhoList = ArrayDeque<Double>()
        val dir = DoubleArray(d)
        val alpha = DoubleArray(memory)
        val thetaNew = DoubleArray(d)
        val gNew = DoubleArray(d)
        var iter = 0
        while (iter < maxIterations && !cancelled()) {
            if (infNorm(g) <= gradTolerance) break
            // two-loop recursion: dir = -H·g
            for (i in 0 until d) dir[i] = -g[i]
            for (m in sList.indices.reversed()) {
                alpha[m] = rhoList[m] * dot(sList[m], dir)
                axpy(-alpha[m], yList[m], dir)
            }
            if (sList.isNotEmpty()) {
                val gamma = dot(sList.last(), yList.last()) / dot(yList.last(), yList.last())
                for (i in 0 until d) dir[i] *= gamma
            } else {
                val gn = sqrt(dot(g, g))
                if (gn > 0) for (i in 0 until d) dir[i] /= max(1.0, gn)
            }
            for (m in sList.indices) {
                val beta = rhoList[m] * dot(yList[m], dir)
                axpy(alpha[m] - beta, sList[m], dir)
            }
            var slope = dot(g, dir)
            if (slope >= 0) { // not a descent direction: reset to steepest descent
                sList.clear(); yList.clear(); rhoList.clear()
                for (i in 0 until d) dir[i] = -g[i]
                slope = dot(g, dir)
            }
            var step = 1.0
            var fNew: Double
            var tries = 0
            while (true) {
                for (i in 0 until d) thetaNew[i] = theta[i] + step * dir[i]
                fNew = problem.eval(thetaNew, gNew)
                if (fNew <= f + 1e-4 * step * slope || tries >= 40) break
                step *= 0.5
                tries++
            }
            if (fNew > f) break // no progress possible at this precision
            val s = DoubleArray(d) { thetaNew[it] - theta[it] }
            val y = DoubleArray(d) { gNew[it] - g[it] }
            val sy = dot(s, y)
            if (sy > 1e-12) {
                if (sList.size == memory) { sList.removeFirst(); yList.removeFirst(); rhoList.removeFirst() }
                sList.addLast(s); yList.addLast(y); rhoList.addLast(1.0 / sy)
            }
            val decrease = f - fNew
            thetaNew.copyInto(theta)
            gNew.copyInto(g)
            f = fNew
            iter++
            if (decrease <= 1e-15 * max(1.0, abs(f))) break // stagnated at double precision
        }
        return iter to f
    }

    /** One example: its features, sender weight [b] (-1: none), label [y], weight [c] and target logit [t]. */
    private class Row(
        val emb: DoubleArray?, val meta: DoubleArray, val hp: IntArray, val hv: DoubleArray, val sp: IntArray,
        val sv: DoubleArray, val b: Int, val y: Double, val c: Double, val t: Double,
    )

    private class Problem(
        val bias: Double, val rows: List<Row>, val theta0: DoubleArray, val lambda: DoubleArray, frozen: BooleanArray,
        val de: Int, val dm: Int, val sOff: Int, val bOff: Int,
    ) {
        /** Coordinates held where they are: the frozen ones, and sender weights pinned at the cap. */
        val fixed = frozen.copyOf()

        /** Returns the objective and writes the gradient into [g], zero on the [fixed] coordinates when [masked]. */
        fun eval(theta: DoubleArray, g: DoubleArray, masked: Boolean = true): Double {
            var loss = 0.0
            for (i in g.indices) {
                val diff = theta[i] - theta0[i]
                loss += 0.5 * lambda[i] * diff * diff
                g[i] = lambda[i] * diff
            }
            val hOff = de + dm
            for (r in rows) {
                var z = bias - r.t // relative to the mark's target
                if (r.emb != null) for (i in 0 until de) z += theta[i] * r.emb[i]
                for (j in 0 until dm) z += theta[de + j] * r.meta[j]
                for (k in r.hp.indices) z += theta[hOff + r.hp[k]] * r.hv[k]
                for (k in r.sp.indices) z += theta[sOff + r.sp[k]] * r.sv[k]
                if (r.b >= 0) z += theta[bOff + r.b]
                loss += r.c * (softplus(z) - r.y * z)
                val res = r.c * (LinearHead.sigmoid(z) - r.y)
                if (r.emb != null) for (i in 0 until de) g[i] += res * r.emb[i]
                for (j in 0 until dm) g[de + j] += res * r.meta[j]
                for (k in r.hp.indices) g[hOff + r.hp[k]] += res * r.hv[k]
                for (k in r.sp.indices) g[sOff + r.sp[k]] += res * r.sv[k]
                if (r.b >= 0) g[bOff + r.b] += res
            }
            if (masked) for (i in g.indices) if (fixed[i]) g[i] = 0.0
            return loss
        }

        private fun softplus(z: Double) = max(z, 0.0) + ln(1.0 + exp(-abs(z)))
    }

    private companion object {
        /** Active-set rounds for the cap; each pins or releases at least one sender weight. */
        const val MAX_ROUNDS = 20

        fun dot(a: DoubleArray, b: DoubleArray): Double {
            var s = 0.0
            for (i in a.indices) s += a[i] * b[i]
            return s
        }

        fun axpy(a: Double, x: DoubleArray, y: DoubleArray) {
            for (i in x.indices) y[i] += a * x[i]
        }

        fun infNorm(a: DoubleArray): Double {
            var m = 0.0
            for (v in a) m = max(m, abs(v))
            return m
        }
    }
}
