package com.example

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "contacts")
data class Contact(
    @PrimaryKey(autoGenerate = true) val id: Int = 0,
    val name: String,
    val phoneNumber: String,
    val photoUri: String?,
    val audioEmbedding: String // Comma-separated float representation of 128D vector
) {
    fun getEmbeddingArray(): FloatArray {
        if (audioEmbedding.isEmpty()) return FloatArray(128)
        return try {
            audioEmbedding.split(",").map { it.toFloat() }.toFloatArray()
        } catch (e: Exception) {
            FloatArray(128)
        }
    }

    companion object {
        fun createEmbeddingString(array: FloatArray): String {
            return array.joinToString(",")
        }
    }
}
