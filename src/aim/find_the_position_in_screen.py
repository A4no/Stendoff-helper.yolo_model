import cv2


def get_box_coordinates(x1, y1, x2, y2):
    return x1, y1, x2, y2


def get_center(x1, y1, x2, y2):
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return int(center_x), int(center_y)


def get_screen_position(center_x, center_y, offset_x=0, offset_y=0):
    screen_x = offset_x + center_x
    screen_y = offset_y + center_y

    return screen_x, screen_y


def draw_box(image, x1, y1, x2, y2):
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)


def draw_center(image, center_x, center_y):
    cv2.circle(image, (center_x, center_y), 5, (0, 0, 255), -1)


def draw_coordinates(image, center_x, center_y):
    text = f"X: {center_x}, Y: {center_y}"

    cv2.putText(
        image,
        text,
        (center_x + 10, center_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )


def show_image(image):
    cv2.imshow("Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()