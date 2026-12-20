package com.omr.thpt2025.ui

import android.graphics.Color
import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import com.omr.thpt2025.R
import com.omr.thpt2025.databinding.ItemBatchSheetBinding
import com.omr.thpt2025.omr.GradedSheetItem

/** Bộ điều phối danh sách các phiếu đã chấm trong chế độ chấm hàng loạt. */
class BatchSheetAdapter(
    private val onItemClick: (GradedSheetItem) -> Unit
) : RecyclerView.Adapter<BatchSheetAdapter.VH>() {

    private var items: List<GradedSheetItem> = emptyList()
    private var activeId: Long = -1L

    fun submit(newItems: List<GradedSheetItem>, currentActiveId: Long) {
        items = newItems
        activeId = currentActiveId
        notifyDataSetChanged()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
        val b = ItemBatchSheetBinding.inflate(LayoutInflater.from(parent.context), parent, false)
        return VH(b)
    }

    override fun getItemCount(): Int = items.size

    override fun onBindViewHolder(holder: VH, position: Int) {
        holder.bind(items[position], position + 1)
    }

    inner class VH(private val b: ItemBatchSheetBinding) : RecyclerView.ViewHolder(b.root) {
        fun bind(item: GradedSheetItem, index: Int) {
            val ctx = b.root.context
            val rec = item.record
            val p1 = rec.fc.values.count { it.isNotEmpty() }
            val p2 = rec.tf.values.count { it.isNotEmpty() }
            val p3 = rec.dg.values.count { it.isNotEmpty() }

            b.tvTitle.text = "$index. ${item.filename}"
            b.tvMeta.text = "SBD: ${rec.sbd.ifEmpty { "—" }} | MĐ: ${rec.mdt.ifEmpty { "—" }} | I:$p1 II:$p2 III:$p3"

            val (badgeText, bgColor, fgColor) = when {
                item.isError -> Triple("LỖI", ContextCompat.getColor(ctx, R.color.status_err_bg), ContextCompat.getColor(ctx, R.color.status_err_fg))
                item.nPosWarn > 0 -> Triple("CB (${item.nPosWarn})", ContextCompat.getColor(ctx, R.color.status_warn_bg), ContextCompat.getColor(ctx, R.color.status_warn_fg))
                item.hasWarning -> Triple("CẢNH BÁO", ContextCompat.getColor(ctx, R.color.status_warn_bg), ContextCompat.getColor(ctx, R.color.status_warn_fg))
                else -> Triple("OK", ContextCompat.getColor(ctx, R.color.status_ok_bg), ContextCompat.getColor(ctx, R.color.status_ok_fg))
            }
            b.tvStatus.text = badgeText
            b.tvStatus.setBackgroundColor(bgColor)
            b.tvStatus.setTextColor(fgColor)

            val selected = item.id == activeId
            b.cardRoot.strokeWidth = if (selected) 4 else 1
            b.cardRoot.strokeColor = if (selected) ContextCompat.getColor(ctx, R.color.brand_secondary) else Color.parseColor("#CBD5E1")
            b.cardRoot.setCardBackgroundColor(if (selected) Color.parseColor("#F0FDFA") else Color.WHITE)

            b.root.setOnClickListener { onItemClick(item) }
        }
    }
}
