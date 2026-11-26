"""Red neuronal (Keras) con focal loss."""
import tensorflow as tf


def crear_modelo_nn(n_features: int) -> tf.keras.Model:
    he = "he_normal"
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(64, activation="relu", kernel_initializer=he),
        tf.keras.layers.Dense(32, activation="relu", kernel_initializer=he),
        tf.keras.layers.Dense(16, activation="relu", kernel_initializer=he),
        tf.keras.layers.Dropout(rate=0.1),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    loss = tf.keras.losses.BinaryFocalCrossentropy(
        gamma=2.0, alpha=0.75, apply_class_balancing=True
    )
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=loss,
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="auprc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return modelo


def entrenar_nn(X_train, y_train, X_val, y_val, epochs=50, batch_size=256, verbose=1):
    modelo = crear_modelo_nn(X_train.shape[1])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_auprc", mode="max", patience=5, restore_best_weights=True
    )
    history = modelo.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=[early_stop], shuffle=False, verbose=verbose,
    )
    return modelo, history


def predecir_nn(modelo, X):
    return modelo.predict(X, verbose=0).ravel()
