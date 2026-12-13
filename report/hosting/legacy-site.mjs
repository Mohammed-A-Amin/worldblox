export default {
  fetch(request) {
    const destination = new URL(request.url);
    destination.protocol = "https:";
    destination.host = "worldblox-cs180.vercel.app";
    destination.port = "";
    return Response.redirect(destination.href, 308);
  }
};
